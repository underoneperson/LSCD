# LSCD: Logit-Standardized Cross-Sample Distillation

Code, training logs, and checkpoints for the paper **Logit-Standardized Cross-Sample Distillation (LSCD)** on CIFAR-100.

> **Note:** The core LSCD implementation files (`code/lscd/losses.py`, `engine.py`, `train.py`, `t1t2.py`, `eval_structure.py`) are withheld from this snapshot and will be re-uploaded separately. The remaining code, configs, logs, and checkpoints are provided for reference.

## Scope

This repository contains the training code and the runs whose results match the final paper:

- **Table 3 (baseline rows)**: KD, DIST, LSKD, LSKD + DIST, MLKD — 3 seeds each on ResNet32×4→ResNet8×4 and ResNet32×4→ShuffleNet-V2.
- **Table 10 (fine-grained design ablation, LSKD-aligned recipe)**: all rows, 3 seeds each on ResNet32×4→ResNet8×4.
- **Table 12 (one-factor-at-a-time hyperparameter sensitivity, LSKD-aligned recipe)**: λ3, λ4, τc sweeps on both pairs; the default ResNet32×4→ResNet8×4 point is the 3-seed mean, all other sweep points are single runs (`n=1`), as stated in the paper.

The paper’s main LSCD numbers in Tables 1–3 (76.89 / 80.32) and the SKD row in Table 3, as well as the original paper-recipe ablation in Table 9, come from the original runs and are not included here. Only runs consistent with the final paper are included.

## Layout

```
code/
  lscd/          LSCD trainer, losses, models, data utilities
  mdistiller/    MDistiller model definitions (mdistiller package)
  tools/         CIFAR-100 preparation helper
  configs/       YAML configs for every included run
  scripts/       Shell scripts to launch the runs
runs/
  table3/<method>/<pair>/s<seed>/
      model.pt       best student checkpoint
      config.yaml
      metrics.csv    per-epoch validation top-1 / top-5
      train.log
      result.json
  table10_12/<variant>/<pair>/s<seed>/
      ...
results/summary.csv
```

- `model.pt` is the best student checkpoint. `torch.load("model.pt")` returns a dict with `model` (state dict), `epoch`, and `val`.
- Logs contain the per-epoch validation accuracy on the official CIFAR-100 10k test split, which is used as the validation split in the paper’s protocol.
- `results/summary.csv` maps each run to its paper-table group, pair, seed, and best Top-1.

## Environment

- Python 3.10+, PyTorch 2.x, torchvision, numpy, Pillow, PyYAML.
- `pip install -r requirements.txt`

## Data and teacher

- **CIFAR-100**: 50,000 training images; the official 10,000 test images are used as the validation split. `code/tools/prepare_cifar100_hf.py` shows the `.npy` export used by the code; `code/lscd/t1t2.py` contains the dataset/loader.
- **Teacher**: ResNet32×4 vanilla teacher from the MDistiller release: <https://github.com/megvii-research/mdistiller/releases/tag/checkpoints> (`cifar_teachers.tar`). Place `resnet32x4_vanilla/ckpt_epoch_240.pth` at `pair.teacher_ckpt`.
- **Config paths**: YAML configs keep the original server paths (`/home/stt/...`). Before running, update `data.root`, `paths.repo`, and `pair.teacher_ckpt`. `paths.repo` must be the directory containing the `mdistiller/` package (here `code/mdistiller`).

## Training

```bash
cd code
python -m lscd.t1t2 --config configs/table3/kd/r32x4_r8x4/s42.yaml --out ../outputs/kd_r8x4_s42
```

Or use the provided shell wrappers:

```bash
bash scripts/run_single.sh configs/table3/kd/r32x4_r8x4/s42.yaml ../outputs/kd_r8x4_s42
bash scripts/train_table3.sh          # all Table 3 baseline runs
bash scripts/train_table10_12.sh       # all Table 10/12 runs
```

## Included results

### Table 3 (baseline rows)

| Method | ResNet32×4→ResNet8×4 | ResNet32×4→ShuffleNet-V2 |
|---|---:|---:|
| KD | 74.65 ± 0.10 | 75.63 ± 0.50 |
| DIST† | 74.14 ± 0.15 | 74.20 ± 0.31 |
| LSKD | 76.42 ± 0.02 | 76.23 ± 0.21 |
| LSKD + DIST | 76.91 ± 0.53 | 76.20 ± 0.33 |
| MLKD | 76.76 ± 0.32 | 78.02 ± 0.45 |

All Table 3 runs are 3-seed means (`runs/table3/`). The paper's LSCD and SKD rows are not in this repository.

### Table 10 (fine-grained ablation, LSKD-aligned recipe, 3 seeds)

| Row | Top-1 (%) | Variant folder |
|---|---:|---|
| KD + RA + DA (w/o Std.) | 73.91 ± 0.46 | `kd_ra_da_wo_std` |
| Std. logits | 76.42 ± 0.02 | `runs/table3/lskd` (ResNet32×4→ResNet8×4) |
| Std. logits + RA (MSE) | 76.25 ± 0.26 | `std_ra_mse` |
| Std. logits + RA (KL) | 76.42 ± 0.11 | `std_ra_kl` |
| Std. logits + DA | 76.38 ± 0.12 | `std_da` |
| LSCD w/o variance | 76.34 ± 0.27 | `lscd_wo_var` |
| LSCD w/o mean | 76.38 ± 0.20 | `lscd_wo_mean` |
| LSCD | 76.59 ± 0.23 | `lscd` |

### Table 12 (hyperparameter sensitivity, LSKD-aligned recipe)

The `sens_*` folders under `runs/table10_12/` contain the λ3, λ4, and τc sweep runs on both pairs. The default ResNet32×4→ResNet8×4 point is `runs/table10_12/lscd/r32x4_r8x4` (3 seeds, 76.59 ± 0.23); the default ShuffleNet-V2 point is `runs/table10_12/lscd/r32x4_shufflev2/s42` (76.43). All other sweep points are single runs (`n=1`).
