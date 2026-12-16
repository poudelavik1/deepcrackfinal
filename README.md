# DeepCrack: final training code

One file, [`train_deepcrack.py`](train_deepcrack.py), trains DeepCrack for concrete crack
segmentation on any dataset of image/mask pairs, chooses the decision threshold on the
validation set, scores the test set once, and predicts crack masks for new photos of any size.

The training recipe is the outcome of the DeepCrack ablation in the thesis benchmark
(baseline-selection repository, `configs/ablation/deepcrack.yaml`): 9 optimizers on a
learning-rate grid and 24 augmentation changes, each compared with the benchmark recipe.
The ablation was run twice; the default recipe is the winner of the second run, on the combined
512 dataset (`--recipe combined512`, Adamax lr 3e-4). The first run's winner (13 Nov 2026 split,
RAdam lr 1e-4) is `--recipe tuned`.

## Default recipe: combined 512 dataset (Adamax, lr 3e-4)

| Setting | Value |
|---|---|
| Architecture | DeepCrack on VGG-16-BN (ImageNet weights; 5 stages, 64/128/256/512/512 channels). A 1×1 side output per stage, upsampled to full size; the five fused by a 1×1 conv into 1 channel. Only the fused output is in the loss. 14.7 M parameters |
| Data | combined 512 (public + own 512 px tiles), grouped split 8,237 / 986 / 985. Training on 256×256 crack-biased crops; val and test on whole tiles, 512 px window, stride 448 |
| Optimizer | **Adamax, lr 3e-4**, weight decay 1e-4 |
| Schedule | 2 warm-up epochs, then cosine decay to 1 % of lr |
| Loss | BCE + Dice, 1:1 |
| Batch, length | 16; 30 to 80 epochs, early stop after 20 epochs without gain |
| Stability | mixed precision, gradient clipping 1.0, EMA 0.999 |
| Augmentation | flips, 90° rotations, mild affine (±15°, scale 0.9–1.1), brightness/contrast and HSV shifts, occasional blur or noise |
| Threshold | best pooled F1 on val (about 0.53), then applied to test |

Results, seeds 0 1 2 on an RTX 4090 ([`results/ablation_c512/`](results/ablation_c512), full
report in [`report.txt`](results/ablation_c512/report.txt)):

| Recipe | Val IoU | Test IoU | Test F1 |
|---|---|---|---|
| **Adamax lr 3e-4 (default)** | **0.4732 ± 0.0010** | **0.3879 ± 0.0012** | 0.5589 |
| AdamW lr 1e-4 (control) | 0.4699 ± 0.0011 | | |
| Benchmark: AdamW lr 3e-4 | 0.4672 ± 0.0010 | 0.3836 ± 0.0010 | 0.5545 |

Adamax beats the benchmark recipe on every seed (val +0.0060, per-tile Wilcoxon p = 3e-9; test
+0.0042, per-tile p = 0.42, so not significant on test). None of the 24 augmentation changes beat
the seed noise, so the benchmark augmentation stays. `python train_deepcrack.py recipe` checks
all 54 settings against [`results/ablation_c512/FINAL.yaml`](results/ablation_c512/FINAL.yaml).

**Final model** (this script, default recipe, combined 512 split, seeds 0 1 2, job 23293 on an
RTX 4090, about 44 min per seed; per-seed metrics and histories in
[`results/final_combined512/`](results/final_combined512)):

| Split | IoU | F1 | Precision | Recall | F1 @ 2 px | AP |
|---|---|---|---|---|---|---|
| val | 0.4727 ± 0.0015 | 0.6420 | 0.6985 | 0.5939 | 0.7199 | 0.6465 |
| **test** | **0.3872 ± 0.0006** | **0.5582** | 0.5981 | 0.5234 | 0.6564 | 0.5305 |

| Seed | Best epoch | Threshold | Val IoU | Test IoU |
|---|---|---|---|---|
| 0 | 48 | 0.545 | 0.4721 | 0.3878 |
| 1 | 46 | 0.541 | 0.4717 | 0.3872 |
| **2 (kept: best val IoU)** | 49 | 0.549 | **0.4745** | 0.3866 |

This reproduces the ablation's Adamax runs (val 0.4732 ± 0.0010, test 0.3879 ± 0.0012) within seed
noise. The weights (`best.pt`) are not in the repository: on the server in
`~/deepcrack_final/combined512/seed_2/best.pt`, and on the laptop under
`baseline selection/runs/final_combined512_20261216/`.

## Quick start

```bash
pip install -r requirements.txt
python train_deepcrack.py train --data /path/to/dataset --out runs/deepcrack_s0 --seed 0
python train_deepcrack.py predict --checkpoint runs/deepcrack_s0/best.pt --images new_photos/ --out predictions/ --overlay
```

`train` ends with the val metrics at the chosen threshold and, when the dataset has a test
split, the test metrics at that same threshold. `predict` writes `<photo>_prob.png` (probability
0-255), `<photo>_mask.png` (crack = 255) and, with `--overlay`, `<photo>_overlay.jpg`.

## Dataset

Image and mask files are paired by name (`tile_0001.jpg` with `tile_0001.png` or
`tile_0001_mask.png`). Masks may be 0/255 or 0/1; any value above half is crack. Either layout:

```
dataset/train/images  dataset/train/masks        a ready-made split (test/ is optional)
dataset/val/images    dataset/val/masks
dataset/test/images   dataset/test/masks

dataset/images        dataset/masks              no split yet: made here, 80/10/10 by source photo
```

When the split is made here, tiles named `<photo>_r0003_c0012` are grouped by `<photo>`, so the
tiles of one photo never end up in two splits (otherwise neighbouring tiles leak into the test
set). The split is saved as `split.json` in the run folder and reused on every rerun.

## The earlier recipe (`--recipe tuned`), and the evidence for each choice

The ablation ran in three stages on the 13 Nov 2026 split (13.6k training tiles), always against
the benchmark recipe (reference: val IoU 0.5520 ± 0.0021 over seeds 0 1 2). Values are pooled val IoU
at the val-chosen threshold. Stage 1 screened 56 single-seed changes (a change counts only beyond
±0.003, about the seed spread); stage 3 retrained the best ones with seeds 1 and 2.

| Recipe, seeds 0 1 2 (stage 3) | Val IoU | Δ vs reference | Per seed |
|---|---|---|---|
| **RAdam lr 1e-4 (final recipe)** | **0.5540 ± 0.0027** | **+0.0020** | +0.0036, +0.0016, +0.0009; Wilcoxon per tile p = 0.003 |
| AdamW lr 1e-4 (control) | 0.5540 ± 0.0019 | +0.0020 | |
| AdamW 3e-4, no HSV jitter | 0.5539 ± 0.0024 | +0.0019 | |
| Reference: AdamW lr 3e-4 (benchmark) | 0.5520 ± 0.0021 | | |

What this means: the gain is small (+0.4 % relative) but consistent, and it comes from the **lower
learning rate**, not from RAdam: AdamW at 1e-4 is just as good. RAdam 1e-4 is kept because it was
the pre-registered rule (best three-seed mean); `--optimizer adamw` gives the same result.
Removing HSV jitter helps by the same amount on its own, but not on top of the lower lr
(RAdam 1e-4 + no HSV, seed 0: 0.5552, below both parts), so HSV jitter stays.

| Setting | Value | Evidence (stage 1, Δ val IoU, seed 0) |
|---|---|---|
| Model | DeepCrack: VGG-16-BN encoder (ImageNet weights), 5 side outputs, 1×1 fusion | The model of this ablation (the crack-specific baseline of the thesis benchmark) |
| Optimizer | **RAdam, lr 1e-4**, weight decay 1e-4 | Best of 30 optimizer/lr settings (+0.0047 with one seed, +0.0020 over three). RAdam at 3e-5: −0.0010; at 3e-4: −0.012; at 1e-3: −0.053 |
| Learning rate | 1e-4, 2 warm-up epochs, cosine to 1 % | The lr matters more than the optimizer: every Adam-type optimizer is best at 1e-4 (Adamax: 3e-4), 0.552–0.557, and collapses at 1e-3 (~0.50); 3e-5 is already too low |
| Crop | 256 × 256, containing a crack when the tile has one | Uniform random crops instead: **−0.0285**, the largest effect found |
| Geometric augmentation | flips, 90° rotations, mild affine (±15°, scale 0.9–1.1) | No 90° rotations: −0.0072 (overfits, stops at epoch 61). No augmentation at all: −0.0069 (stops at epoch 43) |
| Photometric augmentation | brightness/contrast ±0.15, HSV jitter (p 0.3), light blur/noise | Stronger brightness/contrast (±0.3): −0.0071. No HSV: see above |
| Added augmentations | none | Elastic, grid distortion, perspective, CLAHE, gamma, shadow, grayscale, sharpen, motion blur, downscale, sensor noise, JPEG, coarse dropout, CutMix: all within ±0.003 |
| Loss | BCE + soft Dice on the fused output | Benchmark protocol |
| Stability | EMA of weights (0.999), mixed precision, gradient clipping 1.0 | Benchmark protocol v2 (removed the ±0.3 epoch-to-epoch swings of v1) |
| Length | 80 epochs, early stop after 20 without gain, not before epoch 30 | Most runs used the full 80 epochs |
| Threshold | best pooled F1 on val, stored in `best.pt` | Used unchanged for test and predictions |

`--recipe benchmark` runs the reference recipe (AdamW 3e-4).

## Final results

Everything below is in [`results/`](results): the recipe as JSON ([`final_recipe.json`](results/final_recipe.json)),
the ablation's winning config in the benchmark's format ([`ablation/FINAL.yaml`](results/ablation/FINAL.yaml)), all
ablation tables (CSV and LaTeX), the full report, the two figures, and the per-seed metrics and
training histories of the final model.

**Ablation test set** (13 Nov 2026 split, used once, after the recipe was fixed on val; seeds 0 1 2,
threshold chosen on val):

| Recipe | Test IoU | F1 | Precision | Recall | F1 @ 2 px | AP |
|---|---|---|---|---|---|---|
| **RAdam lr 1e-4 (final)** | **0.5455 ± 0.0098** | 0.7059 | 0.7110 | 0.7012 | 0.7755 | 0.7331 |
| Benchmark (AdamW lr 3e-4) | 0.5360 ± 0.0085 | 0.6979 | 0.6991 | 0.6969 | 0.7668 | 0.7219 |

The final recipe is better on test by **+0.0095 IoU**, on every seed (+0.0085, +0.0129, +0.0073;
Wilcoxon on per-tile test IoU p = 0.0003). That is more than its val gain (+0.0020); both say the
lower learning rate helps a little but consistently.

**Final model** (this script, 16 Nov 2026 split: 19,589 / 2,449 / 2,448 tiles, seeds 0 1 2):

| Split | IoU | F1 | Precision | Recall | F1 @ 2 px | AP |
|---|---|---|---|---|---|---|
| val | 0.5430 ± 0.0051 | 0.7039 | 0.7163 | 0.6919 | 0.7980 | 0.7350 |
| **test** | **0.5733 ± 0.0013** | **0.7288** | 0.7413 | 0.7168 | 0.8306 | 0.7728 |

**Combining models or flipped images does not pay off.** `ensemble` (job on the 16 Nov split,
each option with its own val-chosen threshold, then only the val winner on test):

| Option | Passes per image | Val IoU | Val AP |
|---|---|---|---|
| seed 0 alone | 1 | 0.5488 | 0.7416 |
| seed 0 + flips (horizontal, vertical) | 3 | **0.5512** | 0.7531 |
| 3 seeds averaged | 3 | 0.5501 | 0.7522 |
| 3 seeds + flips | 9 | 0.5492 | 0.7551 |

Val chose seed 0 + flips; on test it gives IoU 0.5745 (F1 0.7297, AP 0.7788) against 0.5739 (F1
0.7292, AP 0.7724) for seed 0 alone: **+0.0006 IoU for 3x the prediction time**. The single model
stays the final model; `predict --ensemble <runs>/ensemble.json` gives the flipped version if the
small AP gain is wanted.

**Training longer does not pay off either.** The same recipe with 100 epochs instead of 80
(`EXTRA_ARGS="--epochs 100"`, seeds 0 1 2, 16 Nov split; 2 h 15 min per seed instead of 1 h 50 min):

| Epochs | Val IoU (seeds 0 / 1 / 2) | Val IoU | Test IoU | Best epochs |
|---|---|---|---|---|
| 80 (final) | 0.5488 / 0.5409 / 0.5394 | 0.5430 ± 0.0051 | **0.5733 ± 0.0013** | 79 / 76 / 59 |
| 100 | 0.5449 / 0.5458 / 0.5490 | 0.5465 ± 0.0021 | **0.5734 ± 0.0013** | 88 / 95 / 88 |

Val is a little higher with 100 epochs (+0.0035, worse for seed 0, within the seed spread), and
test is unchanged (+0.0001), so the 80 epochs of the ablation stay.

The model to use is **seed 0** (best val IoU, 0.5488; best epoch 79, threshold 0.518; test IoU
0.5739). It was chosen on val, never on test. The weights (`best.pt`, about 56 MB each) are kept
outside this repository. Test numbers of the two splits are not comparable: they are different
tiles.

## Same recipe as the ablation

`python train_deepcrack.py recipe [--recipe combined512|tuned]` compares every setting of that
ablation's winner ([`results/ablation_c512/FINAL.yaml`](results/ablation_c512/FINAL.yaml) or
[`results/ablation/FINAL.yaml`](results/ablation/FINAL.yaml)) with this script: 26 are fields of the
recipe (optimizer, schedule, EMA, crop, each augmentation and its strength, evaluation window), and
28 are fixed in the code (model, loss, crack-biased crop, no deep supervision or TTA, and the 14
extra augmentations of the ablation switched off). **All 54 match**; the command exits with an
error if one ever differs.

The training itself was checked against the ablation code too: from the same seed (4 epochs on a
small dataset, CPU), this script and the benchmark's `train.py` with `FINAL.yaml` give
**bit-identical** weights, EMA weights and optimizer state. On a GPU, both are non-deterministic in
the same small way (cuDNN), so seeds then differ by about ±0.002 val IoU.

## Commands

```bash
python train_deepcrack.py train    --data DATA --out RUN [--seed 0] [--recipe combined512|tuned|benchmark]
                                   [--epochs 80] [--batch-size 16] [--lr 3e-4] [--optimizer adamax] [--crop-size 256]
python train_deepcrack.py evaluate --checkpoint RUN/best.pt --data DATA --split test [--threshold T] [--save m.json]
python train_deepcrack.py predict  --checkpoint RUN/best.pt --images FOLDER_OR_IMAGE --out OUT [--overlay]
python train_deepcrack.py summarize RUNS        # RUNS/seed_0, seed_1, ...: mean ± std, and the run to keep
python train_deepcrack.py recipe [--recipe combined512|tuned]   # the recipe vs its ablation's FINAL.yaml
```

- A run folder that has `FINISHED` is skipped (`--force` retrains it); an interrupted run resumes
  from `last.pt`.
- Images larger than 1024 px are predicted with a 512 px sliding window (stride 448) and the
  overlaps are averaged, so full drone photos can be passed to `predict` directly.
- Seeds change the result by about ±0.002 val IoU. For numbers to report, train seeds 0, 1 and 2
  and give the mean ± std: `summarize` prints them per split, writes `summary.json` / `summary.csv`,
  and names the run to keep (best val IoU, so the choice never looks at test).

## Outputs of `train`

| File | Content |
|---|---|
| `best.pt` | EMA weights of the best epoch (val IoU at 0.5), the recipe and the val-chosen threshold |
| `last.pt` | Everything needed to resume |
| `history.csv` | Per epoch: lr, train loss, val IoU / F1 / precision / recall at 0.5, seconds |
| `val_metrics.json`, `test_metrics.json` | IoU, F1, precision, recall, F1 at 2 px tolerance, average precision, threshold |
| `recipe.json`, `split.json` | Settings of the run; the split, when it was made here |

The metrics are the benchmark's: pooled over all pixels of a split, F1 at 2 px tolerance counts a
predicted pixel as correct within 2 px of a labelled one and vice versa.

## combined_v1: own drone data + public datasets

[`train_deepcrack_combined.py`](train_deepcrack_combined.py) trains the same recipe on the combined_v1 dataset
(11,333 train / 1,126 val / 3,172 test tiles: own RAMA8, EH104, EAST, KCP + public CSD, UDTRI, NCCD). It imports the
model, the recipe and the augmentation from `train_deepcrack.py` unchanged, so they are the ablation's
(`python train_deepcrack_combined.py recipe`: 54 of 54 settings match `FINAL.yaml`). `best.pt` has the same format, so
`train_deepcrack.py predict` uses it directly.

What changes, because the dataset asks for it (its `README.md`):

| | combined_v1 script (default) | as in the ablation |
|---|---|---|
| Ignore maps (1 px ring around every crack) | left out of the loss and not scored; all-pixel scores stored too (`IoU(all)`, `metrics_all_pixels`) | `--no-ignore` |
| Sampling | own and public 50 % of the draws each (manifest `weight`), 11,333 draws per epoch | `--sampling uniform` |
| Val | own tiles only: best epoch and threshold are chosen on your imagery | |
| Test | at the val threshold, per source, per domain (own, public, CSD), all, and `own_macro` (mean of the 4 own sources) | one pooled number |

Checked on CPU before the first server run: with no ignored pixel the loss and both metric sets equal `bce_dice` and
`score_split` exactly; the ignore map gets the same crop, flips, rotation and affine warp as the mask (60/60 tiles);
NCCD's 224 px tiles are padded to the 256 crop; balanced sampling draws 49.5 % own tiles; `evaluate` reproduces the
test scores of `train`; an interrupted run resumes from `last.pt`.

Upload the dataset once (laptop, PowerShell; about 1.2 GB), then train on ASL:

```powershell
tar -cf "$env:TEMP\combined_v1.tar" -C "E:\STRUCTURAL ENGINEERING\thesis\crackdetection\DATASETS\New dataset" combined_v1
scp "$env:TEMP\combined_v1.tar" asl.ait.ac.th:~/
```

```bash
tar -xf ~/combined_v1.tar -C ~ && rm ~/combined_v1.tar                                  # -> ~/combined_v1
cd ~/deepcrackfinal && git pull
DATA=~/combined_v1 OUT=~/deepcrack_runs/combined_v1 sbatch --array=0-2 slurm/train_combined.sbatch   # seeds 0 1 2
DATA=~/combined_v1 RUNS=~/deepcrack_runs/combined_v1 PER_TILE=1 sbatch slurm/evaluate_combined.sbatch  # optional rescoring
```

Each seed writes `seed_n/test_per_source.csv`; after every finished seed, `summary.csv` holds mean ± std per split and
group (rows `test,own` / `RAMA8` / `EH104` / `EAST` / `KCP` / `own_macro` are the thesis result; public rows show how
it generalizes). The test split has few crack tiles from EAST (34) and KCP (44), so those two vary more between seeds.
A seed takes about as long as the ablation runs (13.6k tiles: 1.3 h on an RTX A6000).

## On the ASL cluster

```bash
git clone https://github.com/poudelavik1/deepcrackfinal.git ~/deepcrackfinal && cd ~/deepcrackfinal
DATA=~/new_dataset OUT=~/deepcrack_runs/new_s0 SEED=0 sbatch slurm/train.sbatch    # one seed
DATA=~/new_dataset OUT=~/deepcrack_runs/new sbatch --array=0-2 slurm/train.sbatch    # seeds 0 1 2
# the combined 512 final model (default recipe, Adamax 3e-4), seeds 0 1 2:
DATA=~/dataset_combined512/combined512_split OUT=~/deepcrack_final/combined512 sbatch --array=0-2 slurm/train.sbatch
DATA=~/new_dataset RUNS=~/deepcrack_runs/new sbatch slurm/evaluate.sbatch            # test set again, every seed
```

`evaluate.sbatch` scores each `best.pt` on the test split with `evaluate` (threshold stored in the
checkpoint, chosen on val), writes `<run>/test_eval.json`, and summarizes the seeds in
`summary_test_eval.csv`. It gives the same numbers as the test scoring at the end of `train`.

With `--array`, task n trains seed n in `OUT/seed_n` and then runs `summarize OUT`, so after the
last seed `OUT/summary.csv` holds the mean ± std. On an account limited to one running job, the
seeds simply run one after another.

The job puts the conda environment on `PATH` (compute nodes have no conda) and reads the
VGG-16-BN ImageNet weights from `~/weights_cache/torch`, which the benchmark already filled. On a
new account, download them once on the login node:
`TORCH_HOME=~/weights_cache/torch python -c "import torchvision; torchvision.models.vgg16_bn(weights='DEFAULT')"`.
A full run (13.6k tiles of 256 px, 80 epochs) takes about 1.3 h on an RTX A6000; time grows with
the number of training tiles (about 1.9 h for 19.6k).

## Using a checkpoint from the benchmark

Checkpoints of the benchmark's DeepCrack runs load directly. They have no stored threshold, so
pass the one from that run's `eval/val_metrics.json`:

```bash
python train_deepcrack.py predict --checkpoint ~/crack_benchmark_runs_v2/ablation_deepcrack/opt_radam_lr1e-4/seed_0/best.pt \
    --threshold 0.584 --images photos/ --out predictions/ --overlay
```
