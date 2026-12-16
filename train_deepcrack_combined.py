#!/usr/bin/env python3
"""DeepCrack on combined_v1 (own drone tiles + public crack datasets) with the final recipe of the DeepCrack ablation.

    python train_deepcrack_combined.py train     --data ~/combined_v1 --out ~/deepcrack_runs/combined_v1/seed_0 --seed 0
    python train_deepcrack_combined.py evaluate  --checkpoint RUN/best.pt --data ~/combined_v1 --split test
    python train_deepcrack_combined.py summarize ~/deepcrack_runs/combined_v1     # seeds: mean +- std, per source
    python train_deepcrack_combined.py recipe                                      # the recipe vs the ablation's FINAL.yaml
    python train_deepcrack.py predict --checkpoint RUN/best.pt --images photos/ --out predictions/ --overlay

Everything that defines the recipe is imported unchanged from train_deepcrack.py, so it is the winner of the DeepCrack
ablation (`recipe` checks all 54 settings against results/ablation/FINAL.yaml):
  model         DeepCrack, VGG-16-BN encoder with ImageNet weights, 5 side outputs fused by a 1x1 conv
  optimization  RAdam lr 1e-4, weight decay 1e-4, 2 warm-up epochs + cosine to 1 %, 80 epochs, batch 16,
                early stop after 20 epochs without gain (not before epoch 30), EMA 0.999, AMP, gradient clipping 1.0
  augmentation  256 x 256 crop that contains a crack when the tile has one, horizontal + vertical flips (p 0.5),
                90-degree rotations (p 0.5), affine (p 0.3, scale 0.9-1.1, +-15 deg), brightness/contrast +-0.15
                (p 0.5), hue/saturation/value (p 0.3), Gaussian blur 3x3 or noise (p 0.15); none of the 14 extra
                augmentations of the ablation (all within seed noise)
  loss          BCE + soft Dice on the fused output; threshold = best pooled F1 on val, stored in best.pt

What combined_v1 adds (see its README.md):
  ignore maps   255 = do not care: a 1 px ring around every labelled crack (own and public data). These pixels are
                left out of the loss and of the metrics; metrics over all pixels are stored as well
                ("metrics_all_pixels", comparable with the earlier runs). --no-ignore trains as in the ablation.
  sampling      own and public tiles 50 % each of the training draws (manifest column 'weight'); one epoch = as many
                draws as there are training tiles. --sampling uniform shuffles the tiles as in the ablation.
  val           own data only, so the best epoch and the threshold are chosen on your own imagery. Each epoch is
                scored by tolerance F1 (a pixel counts within 3 px of the other mask, ignored pixels left out), best
                of thresholds 0.1-0.7, per source and over all val tiles ("ALL" picks the best epoch).
  test          at the val threshold, per source (RAMA8, EH104, EAST, KCP = the thesis result; CSD_*, NCCD, UDTRI),
                per domain (own, public, CSD), over everything, and own_macro = mean of the own sources.

Outputs of `train` in --out: best.pt (EMA weights + val threshold; train_deepcrack.py predict/evaluate read it too),
last.pt (resume), history.csv, recipe.json, val_metrics.json, test_metrics.json, test_per_source.csv, FINISHED.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, RandomSampler, WeightedRandomSampler

import train_deepcrack as base
from train_deepcrack import LEVELS, RECIPES, distance_to, metrics_line, ratio, scores

OWN_SOURCES = ("RAMA8", "EH104", "EAST", "KCP")


# =========================================================================== #
# Data: combined_v1 layout, read through its manifest
# =========================================================================== #
@dataclass(frozen=True)
class Tile:
    name: str
    split: str
    source: str
    domain: str     # own | public
    weight: float   # sampling weight of a train tile (own and public sum to 0.5 each)
    folder: Path    # DATA/<split>

    def path(self, kind: str) -> Path:
        return self.folder / kind / (self.name + (".jpg" if kind == "images" else ".png"))


def load_tiles(root: Path) -> dict[str, list[Tile]]:
    """Tiles per split from DATA/manifest_all.csv; every listed image, mask and ignore file must exist."""
    manifest = root / "manifest_all.csv"
    if not manifest.exists():
        raise SystemExit(f"{manifest} not found: --data must be the combined_v1 folder")
    splits: dict[str, list[Tile]] = defaultdict(list)
    with manifest.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            splits[row["split"]].append(Tile(row["file"], row["split"], row["source"], row["domain"],
                                             float(row["weight"] or 0), root / row["split"]))
    for split, tiles in splits.items():
        for kind in ("images", "masks", "ignore"):
            folder = root / split / kind
            present = set(os.listdir(folder)) if folder.is_dir() else set()
            missing = [tile.name for tile in tiles if tile.path(kind).name not in present]
            if missing:
                raise SystemExit(f"{len(missing)} tiles of the manifest have no file in {folder}, e.g. {missing[:3]}")
    if not splits.get("train") or not splits.get("val"):
        raise SystemExit(f"{manifest} has no train or no val tiles")
    return dict(splits)


def spread(tiles: list[Tile], count: int) -> list[Tile]:
    """Every k-th tile (quick tests): the manifest is ordered by source, so every source keeps some tiles."""
    if not count or count >= len(tiles):
        return tiles
    step = len(tiles) / count
    return [tiles[int(i * step)] for i in range(count)]


def read_tile(tile: Tile) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """RGB uint8 image, {0,1} crack mask, {0,1} ignore map (never on a crack pixel)."""
    image = base.read_image(tile.path("images"))
    mask = cv2.imread(str(tile.path("masks")), cv2.IMREAD_GRAYSCALE)
    ignore = cv2.imread(str(tile.path("ignore")), cv2.IMREAD_GRAYSCALE)
    if mask is None or ignore is None or mask.shape != image.shape[:2] or ignore.shape != mask.shape:
        raise ValueError(f"{tile.split}/{tile.name}: image, mask and ignore map must be readable and of one size")
    crack = mask >= 128
    return image, crack.astype(np.uint8), ((ignore >= 128) & ~crack).astype(np.uint8)


def make_transform(recipe: base.Recipe, seed: int):
    """The ablation's augmentation (train_deepcrack.train_transform, unchanged); the ignore map is a second mask, so it
    gets the same crop, flips, rotations and affine warp as the crack mask. The crop still looks only at the cracks."""
    transform = base.train_transform(recipe, seed)
    transform.add_targets({"ignore": "mask"})
    return transform


class TrainSet(Dataset):
    def __init__(self, tiles: list[Tile], transform, use_ignore: bool):
        self.tiles, self.transform, self.use_ignore = tiles, transform, use_ignore

    def __len__(self) -> int:
        return len(self.tiles)

    def __getitem__(self, index: int):
        image, mask, ignore = read_tile(self.tiles[index])
        if not self.use_ignore:
            ignore[:] = 0
        out = self.transform(image=image, mask=mask, ignore=ignore)
        image_tensor, mask_tensor = base.to_tensors(out["image"], out["mask"])
        valid = 1.0 - torch.from_numpy(np.ascontiguousarray(out["ignore"])).unsqueeze(0).float()
        return image_tensor, mask_tensor, valid


def make_sampler(tiles: list[Tile], mode: str, generator: torch.Generator):
    if mode == "uniform":
        return RandomSampler(tiles, generator=generator)
    weights = torch.tensor([tile.weight for tile in tiles], dtype=torch.double)
    if not bool((weights > 0).all()):
        raise SystemExit("Some train tiles have no 'weight' in the manifest: rebuild it (build_combined.py manifest) "
                         "or train with --sampling uniform")
    return WeightedRandomSampler(weights, num_samples=len(tiles), replacement=True, generator=generator)


class EvalSet(Dataset):
    """Whole tiles at native size; label 0 = background, 1 = crack, 2 = ignored."""

    def __init__(self, tiles: list[Tile]):
        self.tiles = tiles

    def __len__(self) -> int:
        return len(self.tiles)

    def sizes(self) -> list[tuple[int, int]]:
        from PIL import Image

        sizes = []
        for tile in self.tiles:
            with Image.open(tile.path("masks")) as image:
                sizes.append((image.size[1], image.size[0]))
        return sizes

    def __getitem__(self, index: int):
        image, mask, ignore = read_tile(self.tiles[index])
        return {"image": base.to_tensors(image), "label": torch.from_numpy(mask + 2 * ignore), "index": index}


def collate_eval(batch):
    return {"image": torch.stack([b["image"] for b in batch]), "label": torch.stack([b["label"] for b in batch]),
            "index": [b["index"] for b in batch]}


def eval_loader(tiles: list[Tile], recipe: base.Recipe, workers: int, batch_size: int = 16) -> DataLoader:
    dataset = EvalSet(tiles)
    return DataLoader(dataset, batch_sampler=base.SizeBuckets(dataset.sizes(), batch_size, recipe.eval_max_side),
                      num_workers=workers, collate_fn=collate_eval, pin_memory=torch.cuda.is_available())


# =========================================================================== #
# Loss and metrics with ignored pixels
# =========================================================================== #
def masked_bce_dice(logits: torch.Tensor, target: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """BCE + soft Dice over the pixels that are not ignored; without ignored pixels it equals train_deepcrack.bce_dice."""
    logits = logits.float()
    bce = (F.binary_cross_entropy_with_logits(logits, target, reduction="none") * valid).sum() / valid.sum().clamp(min=1)
    probability, target = torch.sigmoid(logits) * valid, target * valid
    dice = (2 * (probability * target).sum() + 1) / (probability.sum() + target.sum() + 1)
    return bce + (1 - dice)


VAL_THRESHOLDS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
VAL_TOLERANCE = 3   # px


def tol_f1(prob: np.ndarray, gt: np.ndarray, ign: np.ndarray, thr: float = 0.5, tol: int = VAL_TOLERANCE):
    """F1 counts where a prediction counts if within `tol` px of a crack, ignore pixels excluded:
    (precision hits, predicted, recall hits, crack pixels)."""
    valid = ign == 0
    pred = (prob >= thr) & valid
    gt = (gt > 0) & valid
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * tol + 1, 2 * tol + 1))
    gt_d = cv2.dilate(gt.astype(np.uint8), k) > 0
    pr_d = cv2.dilate(pred.astype(np.uint8), k) > 0
    tp_p = (pred & gt_d).sum()
    tp_r = (gt & pr_d).sum()
    return tp_p, pred.sum(), tp_r, gt.sum()


def best_of(counts: np.ndarray) -> dict[str, float]:
    """Best F1 over VAL_THRESHOLDS from summed tol_f1 counts (rows = thresholds)."""
    P = counts[:, 0] / np.maximum(counts[:, 1], 1)
    R = counts[:, 2] / np.maximum(counts[:, 3], 1)
    F = 2 * P * R / np.maximum(P + R, 1e-9)
    i = int(F.argmax())
    return {"threshold": VAL_THRESHOLDS[i], "precision": float(P[i]), "recall": float(R[i]), "f1": float(F[i])}


@torch.no_grad()
def val_tol_f1(model, loader: DataLoader, tiles: list[Tile], recipe: base.Recipe,
               device: torch.device) -> dict[str, dict[str, float]]:
    """Per-epoch val score: tolerance F1 (VAL_TOLERANCE px, ignore pixels excluded), best of VAL_THRESHOLDS, for each
    source and for "ALL" (all val tiles pooled; this one picks the best epoch)."""
    model.eval()
    acc: dict[str, np.ndarray] = defaultdict(lambda: np.zeros((len(VAL_THRESHOLDS), 4)))
    for batch in loader:
        prob = base.predict_probability(model, batch["image"].to(device, non_blocking=True), recipe, recipe.amp)
        prob = prob.float().squeeze(1).cpu().numpy()
        label = batch["label"].numpy()
        for p, lab, index in zip(prob, label, batch["index"]):
            gt, ign = (lab == 1).astype(np.uint8), (lab == 2).astype(np.uint8)
            counts = np.array([tol_f1(p, gt, ign, t) for t in VAL_THRESHOLDS], dtype=np.float64)
            acc[tiles[index].source] += counts
            acc["ALL"] += counts
    return {src: best_of(a) for src, a in sorted(acc.items())}


def report(val: dict[str, dict[str, float]]) -> None:
    for src, m in val.items():
        print(f"    {src:8s} best thr {m['threshold']:.1f}  P {m['precision']:.3f}  R {m['recall']:.3f}  "
              f"F1 {m['f1']:.3f}", flush=True)


@torch.no_grad()
def collect(model, loader: DataLoader, recipe: base.Recipe, device: torch.device):
    """(8-bit probability, label) per tile, in dataset order."""
    model.eval()
    collected: list[Any] = [None] * len(loader.dataset)
    for batch in loader:
        probability = base.predict_probability(model, batch["image"].to(device, non_blocking=True), recipe, recipe.amp)
        prob_u8 = (probability * 255.0).round().clamp(0, 255).to(torch.uint8).cpu().numpy()
        labels = batch["label"].numpy()
        for i, index in enumerate(batch["index"]):
            collected[index] = (prob_u8[i, 0], labels[i])
    return collected


def curve(positive: np.ndarray, negative: np.ndarray, threshold_index: int | None = None):
    """Pooled scores at prob >= k/255 from probability histograms of crack and background pixels (as in
    train_deepcrack.score_split); threshold_index None: the k with the best F1."""
    tp = np.cumsum(positive[::-1])[::-1][1:].astype(np.float64)
    fp = np.cumsum(negative[::-1])[::-1][1:].astype(np.float64)
    fn = positive.sum() - tp
    with np.errstate(divide="ignore", invalid="ignore"):
        f1 = np.where(2 * tp + fp + fn > 0, 2 * tp / (2 * tp + fp + fn), 0)
        precision = np.where(tp + fp > 0, tp / (tp + fp), 1.0)
        recall = np.where(tp + fn > 0, tp / (tp + fn), 0.0)
    recall_ext, precision_ext = np.concatenate([recall, [0.0]]), np.concatenate([precision, [1.0]])
    average_precision = float(np.sum((recall_ext[:-1] - recall_ext[1:]) * precision_ext[:-1]))
    if threshold_index is None:
        threshold_index = int(np.argmax(f1)) + 1
    k = threshold_index - 1
    return threshold_index, {**scores(tp[k], fp[k], fn[k]), "average_precision": average_precision}


def groups_of(tiles: list[Tile]) -> dict[str, list[int]]:
    """Tile indices of: all, own, each own source, public, CSD, each public source."""
    by_source: dict[str, list[int]] = defaultdict(list)
    own, public, csd = [], [], []
    for index, tile in enumerate(tiles):
        by_source[tile.source].append(index)
        (own if tile.domain == "own" else public).append(index)
        if tile.source.startswith("CSD"):
            csd.append(index)
    groups = {"all": list(range(len(tiles)))}
    if own and public:
        groups["own"] = own
    own_sources = [s for s in OWN_SOURCES if s in by_source]
    own_sources += sorted(s for s in by_source if s not in OWN_SOURCES and tiles[by_source[s][0]].domain == "own")
    groups.update({source: by_source[source] for source in own_sources})
    if own and public:
        groups["public"] = public
    if len({tiles[i].source for i in csd}) > 1:
        groups["CSD"] = csd
    groups.update({source: by_source[source] for source in sorted(by_source) if source not in groups})
    return groups


COUNTS = ("tp", "fp", "fn", "fp_ignored", "pred_hit", "pred_hit_ignored", "gt", "gt_hit")


def score(collected, tiles: list[Tile], threshold_index: int | None, tolerance: int, per_tile: bool = False):
    """Metrics of a split for every group of tiles. Ignored pixels are not scored ("metrics"); "metrics_all_pixels"
    scores them as background. threshold_index None: chosen here (best pooled F1 over all tiles, ignored excluded)."""
    hist = np.zeros((len(tiles), 3, LEVELS), np.int64)   # probability histograms: background, crack, ignored
    for row, (prob, label) in enumerate(collected):
        for value in range(3):
            hist[row, value] = np.bincount(prob[label == value], minlength=LEVELS)
    chosen_here = threshold_index is None
    if chosen_here:
        threshold_index, _ = curve(hist[:, 1].sum(0), hist[:, 0].sum(0))
    counts = np.zeros((len(tiles), len(COUNTS)), np.int64)
    for row, (prob, label) in enumerate(collected):
        pred, crack, ignored = prob >= threshold_index, label == 1, label == 2
        near_crack, near_pred = distance_to(crack) <= tolerance, distance_to(pred) <= tolerance
        tp, gt = int((pred & crack).sum()), int(crack.sum())
        counts[row] = (tp, int((pred & (label == 0)).sum()), gt - tp, int((pred & ignored).sum()),
                       int((pred & ~ignored & near_crack).sum()), int((pred & ignored & near_crack).sum()),
                       gt, int((crack & near_pred).sum()))

    def group_metrics(rows: list[int]) -> dict[str, Any]:
        h, c = hist[rows].sum(0), dict(zip(COUNTS, counts[rows].sum(0).tolist()))
        _, scored = curve(h[1], h[0], threshold_index)
        _, every = curve(h[1], h[0] + h[2], threshold_index)
        tol_recall = ratio(c["gt_hit"], c["gt"])
        for metrics, hit, predicted in ((scored, c["pred_hit"], c["tp"] + c["fp"]),
                                        (every, c["pred_hit"] + c["pred_hit_ignored"], c["tp"] + c["fp"] + c["fp_ignored"])):
            tol_precision = ratio(hit, predicted)
            metrics.update({f"tol_f1_{tolerance}px": ratio(2 * tol_precision * tol_recall, tol_precision + tol_recall),
                            f"tol_precision_{tolerance}px": tol_precision, f"tol_recall_{tolerance}px": tol_recall})
        return {"n_tiles": len(rows), "metrics": scored, "metrics_all_pixels": every}

    named = groups_of(tiles)
    groups: dict[str, Any] = {name: group_metrics(rows) for name, rows in named.items()}
    own_sources = [name for name, rows in named.items()
                   if name not in ("all", "own", "public", "CSD") and tiles[rows[0]].domain == "own"]
    if len(own_sources) > 1:   # own_macro right after the last own source
        ordered: dict[str, Any] = {}
        for name, group in groups.items():
            ordered[name] = group
            if name == own_sources[-1]:
                ordered["own_macro"] = macro(groups, own_sources)
        groups = ordered
    result = {"threshold": threshold_index / 255.0, "threshold_index": threshold_index,
              "threshold_source": "best pooled F1 on this split (ignored pixels excluded)" if chosen_here else "chosen on val",
              "n_tiles": len(tiles), "metrics": groups["all"]["metrics"],
              "metrics_all_pixels": groups["all"]["metrics_all_pixels"], "groups": groups}
    if per_tile:
        result["per_tile"] = [{"name": tile.name, "source": tile.source, **dict(zip(COUNTS, counts[row].tolist())),
                               "iou": round(ratio(counts[row][0], counts[row][0] + counts[row][1] + counts[row][2]), 6)}
                              for row, tile in enumerate(tiles)]
    return result


def macro(groups: dict[str, Any], names: list[str]) -> dict[str, Any]:
    """Unweighted mean of the metrics of several sources (each site counts the same, whatever its tile count)."""
    out: dict[str, Any] = {"n_tiles": sum(groups[n]["n_tiles"] for n in names), "sources": list(names)}
    for kind in ("metrics", "metrics_all_pixels"):
        out[kind] = {key: float(np.mean([groups[n][kind][key] for n in names])) for key in groups[names[0]][kind]}
    return out


def print_groups(split: str, result: dict[str, Any], tolerance: int) -> None:
    tol = f"tol_f1_{tolerance}px"
    print(f"[{split}] threshold {result['threshold']:.3f} ({result['threshold_source']}); "
          f"ignored pixels not scored, last column over all pixels")
    print(f"  {'group':<17}{'tiles':>6}{'IoU':>8}{'F1':>8}{'Prec':>8}{'Rec':>8}{f'F1@{tolerance}px':>9}{'AP':>8}{'IoU(all)':>10}")
    for name, group in result["groups"].items():
        m, a = group["metrics"], group["metrics_all_pixels"]
        print(f"  {name:<17}{group['n_tiles']:>6}{m['iou']:>8.4f}{m['f1']:>8.4f}{m['precision']:>8.4f}"
              f"{m['recall']:>8.4f}{m[tol]:>9.4f}{m['average_precision']:>8.4f}{a['iou']:>10.4f}")
    sys.stdout.flush()


def write_group_csv(result: dict[str, Any], path: Path) -> None:
    keys = list(result["metrics"])
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["group", "tiles", *keys, "iou_all_pixels", "f1_all_pixels"])
        for name, group in result["groups"].items():
            writer.writerow([name, group["n_tiles"], *(round(group["metrics"][k], 6) for k in keys),
                             round(group["metrics_all_pixels"]["iou"], 6), round(group["metrics_all_pixels"]["f1"], 6)])


# =========================================================================== #
# Commands
# =========================================================================== #
def train(args: argparse.Namespace) -> int:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "FINISHED").exists() and not args.force:
        print(f"[skip] {out} is finished (--force retrains it)")
        return 0
    recipe = base.recipe_from_args(args)
    last_path, best_path, history_path = out / "last.pt", out / "best.pt", out / "history.csv"
    resume = last_path.exists() and not args.force
    if not resume:
        for stale in (last_path, best_path, history_path, out / "FINISHED", out / "val_metrics.json",
                      out / "test_metrics.json", out / "test_per_source.csv"):
            stale.unlink(missing_ok=True)
    base.seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    workers = args.workers if args.workers is not None else base.default_workers()
    splits = load_tiles(Path(args.data))
    if args.max_tiles:   # quick test runs only
        splits = {split: spread(tiles, args.max_tiles) for split, tiles in splits.items()}
    settings = {"sampling": args.sampling, "ignore_in_loss": not args.no_ignore}
    (out / "recipe.json").write_text(json.dumps({**asdict(recipe), **settings, "seed": args.seed, "data": str(args.data)},
                                                indent=2), encoding="utf-8")

    model = base.build_model(not args.no_pretrained).to(device)
    optimizer = base.make_optimizer(model, recipe)
    scheduler = base.make_scheduler(optimizer, recipe)
    scaler = base.grad_scaler(device, recipe.amp)
    ema = base.EMA(model, recipe.ema_decay)
    state = {"epoch": 0, "best_f1": -1.0, "best_epoch": 0, "bad_epochs": 0}
    if resume:
        checkpoint = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model"])
        ema.module.load_state_dict(checkpoint["ema"])
        ema.updates = checkpoint["ema_updates"]
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        scaler.load_state_dict(checkpoint["scaler"])
        state = checkpoint["state"]
        if "best_f1" not in state:
            raise SystemExit(f"{last_path} was saved with the old val metric (IoU at 0.5): delete {out} and start again")
        torch.set_rng_state(checkpoint["torch_rng"])
        print(f"[resume] from epoch {state['epoch']} (best val tol-F1 {state['best_f1']:.4f} at epoch {state['best_epoch']})")

    generator = torch.Generator()
    generator.manual_seed(args.seed)
    train_tiles = splits["train"]
    train_set = TrainSet(train_tiles, make_transform(recipe, args.seed), not args.no_ignore)
    loader = DataLoader(train_set, batch_size=recipe.batch_size, sampler=make_sampler(train_tiles, args.sampling, generator),
                        drop_last=len(train_set) > recipe.batch_size, num_workers=workers,
                        pin_memory=device.type == "cuda", worker_init_fn=base.seed_worker, generator=generator,
                        persistent_workers=workers > 0)
    val_loader = eval_loader(splits["val"], recipe, workers)
    n_own = sum(tile.domain == "own" for tile in train_tiles)
    share = (sum(t.weight for t in train_tiles if t.domain == "own") / max(1e-12, sum(t.weight for t in train_tiles))
             if args.sampling == "balanced" else n_own / len(train_tiles))
    print(f"[train] DeepCrack on combined_v1 | recipe {recipe.name}: {recipe.optimizer} lr {recipe.lr:g}, "
          f"HSV p {recipe.hsv_p}, crop {recipe.crop_size} | ignore in loss: {'no' if args.no_ignore else 'yes'} | "
          f"seed {args.seed} | {base.device_name(device)} | workers {workers}\n"
          f"        tiles: train {len(train_tiles)} (own {n_own}, public {len(train_tiles) - n_own}; "
          f"{args.sampling} sampling, own {share:.0%} of draws), val {len(splits['val'])}, "
          f"test {len(splits.get('test', []))} | out {out}", flush=True)

    while state["epoch"] < recipe.epochs:
        epoch, started = state["epoch"], time.time()
        model.train()
        total_loss, batches, skipped = 0.0, 0, 0
        for images, masks, valid in loader:
            images = images.to(device, non_blocking=True)
            masks, valid = masks.to(device, non_blocking=True), valid.to(device, non_blocking=True)
            with base.autocast(device, recipe.amp):
                logits = model(images)
            loss = masked_bce_dice(logits, masks, valid)
            optimizer.zero_grad(set_to_none=True)
            if not torch.isfinite(loss):   # one fp16 overflow should not end the run
                skipped += 1
                if skipped > max(20, len(loader) // 50):
                    raise FloatingPointError(f"non-finite loss in {skipped} steps of epoch {epoch + 1}: diverged")
                continue
            scaler.scale(loss).backward()
            if recipe.grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), recipe.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            ema.update(model)
            total_loss += float(loss.detach())
            batches += 1
        val = val_tol_f1(ema.module, val_loader, splits["val"], recipe, device)
        best = val["ALL"]
        lr = optimizer.param_groups[0]["lr"]
        scheduler.step()
        state["epoch"] = epoch + 1
        improved = best["f1"] > state["best_f1"]
        if improved:
            state.update(best_f1=best["f1"], best_epoch=epoch + 1, bad_epochs=0)
            base.atomic_save({"model": ema.module.state_dict(), "recipe": asdict(recipe), "settings": settings,
                              "epoch": epoch + 1, "val_tol_f1": best["f1"], "val_tol_f1_threshold": best["threshold"], "threshold": None,
                              "arch": "deepcrack_vgg16bn", "data": "combined_v1"}, best_path)
        else:
            state["bad_epochs"] += 1
        seconds = time.time() - started
        with history_path.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            if handle.tell() == 0:
                writer.writerow(["epoch", "lr", "train_loss", "val_f1", "val_threshold", "val_precision", "val_recall"]
                                + [f"f1_{src}" for src in val if src != "ALL"] + ["seconds"])
            writer.writerow([epoch + 1, f"{lr:.3e}", round(total_loss / max(1, batches), 5), round(best["f1"], 5),
                             best["threshold"], round(best["precision"], 5), round(best["recall"], 5)]
                            + [round(m["f1"], 5) for src, m in val.items() if src != "ALL"] + [round(seconds, 1)])
        base.atomic_save({"model": model.state_dict(), "ema": ema.module.state_dict(), "ema_updates": ema.updates,
                          "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                          "scaler": scaler.state_dict(), "state": state, "torch_rng": torch.get_rng_state()}, last_path)
        print(f"epoch {epoch + 1:3d}/{recipe.epochs} | lr {lr:.2e} | loss {total_loss / max(1, batches):.4f} | "
              f"val tol-F1 {best['f1']:.4f} @ {best['threshold']:.1f}{' *' if improved else ''} | {seconds:.0f}s", flush=True)
        report(val)
        if state["bad_epochs"] >= recipe.patience and state["epoch"] >= recipe.min_epochs:
            print(f"[early stop] no val tol-F1 gain for {recipe.patience} epochs")
            break

    # Threshold on val (best pooled F1) with the best checkpoint; then the test split once, at that threshold.
    best = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(best["model"])
    summary = {"best_epoch": state["best_epoch"], "epochs_run": state["epoch"], "seed": args.seed,
               "recipe": asdict(recipe), **settings, "device": base.device_name(device)}
    val_result = score(collect(model, val_loader, recipe, device), splits["val"], None, recipe.tolerance_px)
    (out / "val_metrics.json").write_text(json.dumps({**summary, **val_result}, indent=2), encoding="utf-8")
    best["threshold"] = val_result["threshold"]
    base.atomic_save(best, best_path)
    print_groups("val", val_result, recipe.tolerance_px)
    if splits.get("test"):
        test_loader = eval_loader(splits["test"], recipe, workers)
        test_result = score(collect(model, test_loader, recipe, device), splits["test"],
                            val_result["threshold_index"], recipe.tolerance_px)
        (out / "test_metrics.json").write_text(json.dumps({**summary, **test_result}, indent=2), encoding="utf-8")
        write_group_csv(test_result, out / "test_per_source.csv")
        print_groups("test", test_result, recipe.tolerance_px)
    (out / "FINISHED").write_text(json.dumps({**summary, "best_val_tol_f1": state["best_f1"]}, indent=2),
                                  encoding="utf-8")
    print(f"[done] best epoch {state['best_epoch']} | {best_path}")
    return 0


def evaluate(args: argparse.Namespace) -> int:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, recipe, threshold = base.load_checkpoint(args.checkpoint, device)
    if args.threshold is not None:
        threshold = args.threshold
    splits = load_tiles(Path(args.data))
    if args.split not in splits:
        raise SystemExit(f"No {args.split} split in {args.data}")
    if threshold is None and args.split != "val":
        raise SystemExit("The checkpoint has no threshold: pass --threshold (chosen on val), or evaluate --split val.")
    tiles = splits[args.split]
    loader = eval_loader(tiles, recipe, args.workers if args.workers is not None else base.default_workers())
    index = None if threshold is None else max(1, min(255, round(threshold * 255)))
    result = score(collect(model, loader, recipe, device), tiles, index, recipe.tolerance_px, per_tile=bool(args.per_tile))
    print_groups(args.split, result, recipe.tolerance_px)
    if args.per_tile:
        rows = result.pop("per_tile")
        with open(args.per_tile, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"[per tile] {len(rows)} tiles -> {args.per_tile}")
    if args.save:
        Path(args.save).write_text(json.dumps(result, indent=2), encoding="utf-8")
        write_group_csv(result, Path(args.save).with_suffix(".csv"))
    return 0


def summarize(args: argparse.Namespace) -> int:
    """Per-seed results of the finished runs in a folder; mean +- std per split and group; the run to keep."""
    root = Path(args.runs)
    runs = sorted(path.parent for path in root.glob("*/FINISHED") if (path.parent / "val_metrics.json").exists())
    if not runs:
        raise SystemExit(f"No finished runs (*/FINISHED with val_metrics.json) under {root}")
    loaded = []
    for run in runs:
        val = json.loads((run / "val_metrics.json").read_text(encoding="utf-8"))
        entry = {"run": run.name, "seed": val.get("seed"), "best_epoch": val.get("best_epoch"),
                 "threshold": val["threshold"], "val": val["groups"]}
        if (run / args.test_file).exists():
            entry["test"] = json.loads((run / args.test_file).read_text(encoding="utf-8"))["groups"]
        loaded.append(entry)
    keep = max(loaded, key=lambda entry: entry["val"]["all"]["metrics"]["iou"])
    table = []
    for split in ("val", "test"):
        have = [entry for entry in loaded if split in entry]
        if not have:
            continue
        for name in have[0][split]:
            values: dict[str, list[float]] = defaultdict(list)
            for entry in have:
                group = entry[split].get(name)
                if group is None:
                    continue
                for key, value in group["metrics"].items():
                    values[key].append(value)
                for key in ("iou", "f1"):
                    values[f"{key}_all_pixels"].append(group["metrics_all_pixels"][key])
            row: dict[str, Any] = {"split": split, "group": name, "tiles": have[0][split][name]["n_tiles"],
                                   "runs": len(values["iou"])}
            for key, numbers in values.items():
                array = np.array(numbers, dtype=np.float64)
                row[f"{key}_mean"] = float(array.mean())
                row[f"{key}_std"] = float(array.std(ddof=1)) if len(array) > 1 else float("nan")
            table.append(row)

    print(f"{'run':<12} {'seed':>4} {'epoch':>5} {'thr':>6} {'val IoU':>8} {'test IoU':>9} {'test own':>9}")
    for entry in loaded:
        test = entry.get("test", {})
        own = test.get("own", test.get("all", {})).get("metrics", {}).get("iou", float("nan"))
        print(f"{entry['run']:<12} {str(entry['seed']):>4} {str(entry['best_epoch']):>5} {entry['threshold']:>6.3f} "
              f"{entry['val']['all']['metrics']['iou']:>8.4f} {test.get('all', {}).get('metrics', {}).get('iou', float('nan')):>9.4f} "
              f"{own:>9.4f}")
    tol = next((key[:-5] for key in table[0] if key.startswith("tol_f1_") and key.endswith("_mean")), "tol_f1_2px")
    for split in ("val", "test"):
        rows = [row for row in table if row["split"] == split]
        if not rows:
            continue
        print(f"\n{split} ({rows[0]['runs']} runs; mean +- std; ignored pixels not scored)")
        print(f"  {'group':<17}{'tiles':>6}{'IoU':>17}{'F1':>17}{'Prec':>8}{'Rec':>8}{tol.replace('tol_f1_', 'F1@'):>8}"
              f"{'AP':>8}{'IoU(all)':>10}")
        for row in rows:
            def pm(key: str) -> str:
                std = row[f"{key}_std"]
                return f"{row[f'{key}_mean']:.4f} +- {std:.4f}" if std == std else f"{row[f'{key}_mean']:.4f}"
            print(f"  {row['group']:<17}{row['tiles']:>6}{pm('iou'):>17}{pm('f1'):>17}{row['precision_mean']:>8.4f}"
                  f"{row['recall_mean']:>8.4f}{row[f'{tol}_mean']:>8.4f}{row['average_precision_mean']:>8.4f}"
                  f"{row['iou_all_pixels_mean']:>10.4f}")
    print(f"\nkeep: {root / keep['run'] / 'best.pt'} (best val IoU {keep['val']['all']['metrics']['iou']:.4f}; "
          f"chosen on val, not test)")
    stem = "summary" if args.test_file == "test_metrics.json" else f"summary_{Path(args.test_file).stem}"
    (root / f"{stem}.json").write_text(json.dumps({"keep": keep["run"], "test_file": args.test_file, "table": table,
                                                   "runs": loaded}, indent=2), encoding="utf-8")
    columns = list(dict.fromkeys(key for row in table for key in row))
    with (root / f"{stem}.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(table)
    print(f"[done] {root / (stem + '.json')}, {root / (stem + '.csv')}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    p = commands.add_parser("train", help="train on combined_v1, choose the threshold on val, score test per source")
    p.add_argument("--data", required=True, help="the combined_v1 folder (with manifest_all.csv)")
    p.add_argument("--out", required=True, help="run folder")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--recipe", choices=sorted(RECIPES), default="tuned",
                   help="tuned = the 13 Nov ablation winner, RAdam 1e-4 (default here, as in the combined_v1 runs); "
                        "combined512 = the combined 512 ablation winner, Adamax 3e-4; benchmark = the reference recipe")
    p.add_argument("--sampling", choices=("balanced", "uniform"), default="balanced",
                   help="balanced: own and public 50 %% of the draws each (manifest weights); uniform: plain shuffling")
    p.add_argument("--no-ignore", action="store_true", help="train on the ignored pixels as background (as in the ablation)")
    p.add_argument("--epochs", type=int)
    p.add_argument("--batch-size", type=int)
    p.add_argument("--lr", type=float)
    p.add_argument("--optimizer", choices=base.OPTIMIZERS)
    p.add_argument("--crop-size", type=int)
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--no-pretrained", action="store_true", help="random init (no ImageNet download; tests only)")
    p.add_argument("--workers", type=int, help="DataLoader workers (default: SLURM_CPUS_PER_TASK, or 0 on Windows)")
    p.add_argument("--max-tiles", type=int, default=0, help="use only N tiles per split, spread over the sources (tests)")
    p.add_argument("--force", action="store_true", help="retrain even if the run folder is finished")
    p.set_defaults(handler=train)

    p = commands.add_parser("evaluate", help="score a checkpoint on a split, per source")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--split", choices=("train", "val", "test"), default="test")
    p.add_argument("--threshold", type=float, help="default: the one stored in the checkpoint (chosen on val)")
    p.add_argument("--workers", type=int)
    p.add_argument("--save", help="write the metrics to this JSON file (and the per-source table next to it as .csv)")
    p.add_argument("--per-tile", help="also write one row per tile (name, source, tp, fp, fn, ..., iou) to this CSV")
    p.set_defaults(handler=evaluate)

    p = commands.add_parser("summarize", help="mean +- std over the seeds in a folder, per source, and the run to keep")
    p.add_argument("runs", help="folder with one run folder per seed (seed_0, seed_1, seed_2)")
    p.add_argument("--test-file", default="test_metrics.json",
                   help="test metrics per run: test_metrics.json (written by train) or test_eval.json (evaluate --save)")
    p.set_defaults(handler=summarize)

    p = commands.add_parser("recipe", help="show the recipe and check it against the ablation's FINAL.yaml")
    p.add_argument("--recipe", choices=sorted(RECIPES), default="tuned")
    p.add_argument("--final", help="FINAL.yaml to compare with (default: the recipe's own, under results/)")
    p.set_defaults(handler=base.check_recipe)

    args = parser.parse_args()
    return args.handler(args)


if __name__ == "__main__":
    sys.exit(main())
