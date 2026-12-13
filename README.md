# Stain-colour augmentation for colorectal tissue classification (PathMNIST)

LCEN360 Neural Network (Deep Learning), Istanbul Arel University, Fall 2026 — final course project.
Team: **Ali Mohamed Ali Abdellatif Elhelisy** (220303928) and **Ahmed Ehab Hassan Ali** (220303975).

Does colour augmentation still help a colon tissue classifier on images from another hospital when the training data are
already Macenko-normalised and only 64 × 64 pixels? Four PyTorch configurations differ in one setting at a time and are
trained with three paired seeds (42, 7, 2026): a small CNN from scratch (**B0**), an ImageNet-pretrained ResNet18 (**E1**),
and E1 with HED stain augmentation (**E2**) or generic RGB colour jitter (**E3**). Validation selects; the external test
split (CRC-VAL-HE-7K, a different centre) is read once.

| Link | |
|---|---|
| Final notebook (opens in Colab) | https://colab.research.google.com/github/alielhelisy/pathmnist-stain-augmentation/blob/main/notebooks/AhmedAli_PathMNIST_Final.ipynb |
| Training-run notebook (Colab T4, 28 Nov 2026) | https://colab.research.google.com/drive/1No1fqwDlM5Xh9Uys6A1sSmPFu5_kmVaD |
| Checkpoints, TensorBoard logs, results (public Drive) | https://drive.google.com/drive/folders/1Z_efGvaxJH1I33H1ZwsWnGJNSDCVV82H |
| Presentation video | https://drive.google.com/file/d/1guGHS6tnN_at5C5NrJEWhto-WSDLWsfy/view?usp=sharing |

## Results (mean ± SD over three seeds)

| Run | Model or change | Validation macro-F1 | External-test macro-F1 | Test accuracy | Gap |
|---|---|---|---|---|---|
| B0 | Small CNN from scratch (baseline) | 0.9948 ± 0.0007 | 0.9048 ± 0.0110 | 0.9296 | 0.090 |
| E1 | ResNet18, ImageNet weights (**selected on validation**) | 0.9956 ± 0.0004 | 0.9176 ± 0.0112 | 0.9377 | 0.078 |
| E2 | E1 + HED stain augmentation | 0.9921 ± 0.0008 | 0.9126 ± 0.0168 | 0.9407 | 0.080 |
| E3 | E1 + RGB colour jitter | 0.9918 ± 0.0002 | 0.9367 ± 0.0060 | 0.9541 | 0.055 |

| Paired comparison (external-test macro-F1) | Mean ± SD | Seeds 42 / 7 / 2026 |
|---|---|---|
| E2-E1 | -0.0049 ± 0.0078 | -0.0116, +0.0036, -0.0068 |
| E3-E1 | +0.0191 ± 0.0091 | +0.0291, +0.0114, +0.0167 |
| E2-E3 | -0.0240 ± 0.0165 | -0.0407, -0.0078, -0.0235 |
| E1-B0 | +0.0128 ± 0.0144 | -0.0010, +0.0277, +0.0117 |

* **Hypothesis not supported:** HED stain augmentation changed external-test macro-F1 by -0.0049 (pre-registered
  rule: at least +0.02, larger than the seed SD, validation drop ≤ 0.01).
* **RGB jitter (E3)** was best on the external centre and most robust to colour perturbation (+0.019 over E1 in every seed,
  McNemar p ≤ 0.005), but below the +0.02 threshold, so it is reported as exploratory.
* **Validation from the training centre could not identify the best model:** E1 was best on validation, E3 on the external
  test. The selection was not changed after testing.

## Repository layout

| Path | Content |
|---|---|
| `notebooks/AhmedAli_PathMNIST_Final.ipynb` | Final notebook with executed outputs: data access, audit, split manifest, EDA, preprocessing, training code, validation, test, analysis, checkpoint loading and inference. The saved outputs come from a clean-folder run with `TRAIN = False` on a CPU (Python 3.14, PyTorch 2.15); every metric equals the Colab results in `results/summary.json` (only the CPU timings differ by machine) |
| `notebooks/AhmedAli_PathMNIST_TrainingRun_Colab_T4.ipynb` | The executed training run of all 12 configurations on a Colab T4 (epoch logs) |
| `configs/experiments.json` | Configurations, hyperparameters, seeds, selection and hypothesis rules, run IDs |
| `data/split_manifest.json` | Dataset source and version, class mapping, counts per split and class, SHA-256 of every split |
| `checkpoints/E1_seed42.pt` | Validation-selected checkpoint; `checkpoints/README.md` lists all 12 with SHA-256 and Drive IDs |
| `logs/tensorboard/<run>/` | TensorBoard logs of the 12 runs (6 scalars × 15 epochs) |
| `results/` | `summary.json` (all measured numbers), `test_probabilities.npz`, comparison and per-run tables, paired tests |
| `figures/` | Learning curves, confusion matrices, per-class recall, robustness, colour-shift errors, failure cases, demo |

## Reproduce

### A. Evaluation and inference without retraining (default)
1. Open the [final notebook in Colab](https://colab.research.google.com/github/alielhelisy/pathmnist-stain-augmentation/blob/main/notebooks/AhmedAli_PathMNIST_Final.ipynb).
2. Runtime → Change runtime type → **T4 GPU**; then Runtime → **Run all**. (`TRAIN = False` is the default in Section 1.)
3. The notebook installs `medmnist==3.0.2`, downloads PathMNIST 64×64 (1.07 GB), downloads the 12 released checkpoints
   and TensorBoard logs from the public Drive folder (under a minute in our tests), and recomputes every table and figure.
   Measured run time of the whole notebook in a clean folder: 16.9 min on a 16-core laptop CPU without GPU (dataset
   already in the medmnist cache).

Expected outputs: Section 7 prints `Selected configuration on validation: E1`; Section 8 prints the external-test table
(e.g. E3 macro-F1 0.9367 ± 0.0060); Section 9 ends with `Hypothesis: NOT SUPPORTED`; Section 13 shows nine test patches
with predicted class and probabilities (6 of 9 correct). Results are written to `PathMNIST_Project/results/summary.json`.

### B. Full retraining (about 4 h on a Colab T4)
Set `TRAIN = True` in Section 1 and Run all. Outputs go to Google Drive (`MyDrive/PathMNIST_Project`); after a
disconnect, Run all again: finished runs are loaded and only missing runs are trained. Measured training time for three
seeds: B0 36 min, E1 28 min, E2 53 min,
E3 118 min (mean epoch 47 / 37 / 71 / 157 s).

### C. Local run (CPU or GPU)
```bash
python -m venv venv && venv/bin/pip install -r requirements.txt      # Windows: venv\Scripts\pip
export PATHMNIST_OUT=./PathMNIST_Project                             # Windows: set PATHMNIST_OUT=PathMNIST_Project
jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 notebooks/AhmedAli_PathMNIST_Final.ipynb
```
`PATHMNIST_OUT` sets the output folder (default `./PathMNIST_Project`; on Colab with `TRAIN = True`, `MyDrive/PathMNIST_Project`).

### Reload the selected checkpoint
See `checkpoints/README.md`: ResNet18 with a 512 → 9 head; input RGB 64×64 scaled to [0, 1] and normalised with the
ImageNet mean (0.485, 0.456, 0.406) and std (0.229, 0.224, 0.225); softmax over the 9 logits. Class mapping:
0 adipose, 1 background, 2 debris, 3 lymphocytes, 4 mucus, 5 smooth muscle, 6 normal colon mucosa,
7 cancer-associated stroma, 8 colorectal adenocarcinoma epithelium.

### TensorBoard
```bash
tensorboard --logdir logs/tensorboard
```

## Data
PathMNIST (MedMNIST v3, `medmnist==3.0.2`, https://medmnist.com/), 64×64 RGB, CC BY 4.0, derived from NCT-CRC-HE-100K and
CRC-VAL-HE-7K (Kather et al., 2019). The official split is used unchanged: 89,996 training and 10,004 validation patches
(NCT-CRC-HE-100K) and 7,180 test patches (CRC-VAL-HE-7K, another centre). The raw data are not included; the notebook
downloads them. `data/split_manifest.json` records counts and SHA-256 fingerprints of the split.

## Hardware and known restrictions
* Results were produced on Google Colab (Tesla T4 GPU, 2 CPU cores, Python 3.13.16, PyTorch 2.14.1+cu130).
* Model-only inference: 12.39 ms (ResNet18) and 9.14 ms (B0) per patch on one CPU thread.
* cuDNN kernels are not forced to be deterministic: retraining gives the same conclusions but can differ in the last
  decimals (a B0 rerun differed by up to 0.009 test macro-F1). Evaluation from the released checkpoints is reproducible.
* Research prototype only; not for diagnosis.

## Troubleshooting
* **Colab disconnected during training:** Run all again; finished runs are loaded from Drive.
* **No GPU:** evaluation and inference run on CPU (16.9 min measured on a 16-core laptop CPU; a fresh Colab CPU-only runtime also reproduced every number); retraining needs a GPU in practice.
* **Dataset download slow or interrupted:** rerun the data cell; medmnist resumes from its cache (`~/.medmnist`).
* **A checkpoint download fails:** check internet access to drive.google.com, or download the file manually from the
  Drive folder into `PathMNIST_Project/checkpoints/`.
* **Windows/Jupyter:** the notebook uses `num_workers = 0` on Windows, where notebook data-loader workers cannot fork.

## Team contributions
| Member | Technical contribution | Evidence (notebook sections) |
|---|---|---|
| Ali Mohamed Ali Abdellatif Elhelisy (220303928) | Data audit and EDA, near-duplicate search, split manifest, loaders and augmentation, training loop with Drive checkpointing and resume, Colab runs, TensorBoard, release/reproduction mode | 1, 2, 3, 5, 6 |
| Ahmed Ehab Hassan Ali (220303975) | Model definitions and initial-weight check, evaluation and metrics, paired comparison and statistical tests, error, colour-shift and robustness analysis, inference demo | 4, 7–13 |

Both members reviewed the label grid and wrote the paper and presentation.

## AI assistance
Claude (Anthropic) helped with code, figures and drafting. All experiments were run by the team on Colab, and every number
in the paper, slides and poster was checked against the notebook outputs and `results/summary.json`.

## References
Kather et al., PLOS Medicine 16(1):e1002730, 2019 · Yang et al., Scientific Data 10:41, 2023 (MedMNIST v2) ·
He et al., CVPR 2016 (ResNet) · Tellez et al., Medical Image Analysis 58:101544, 2019 · Klauschen et al., Annu. Rev.
Pathol. 19:541–570, 2024. The full list is in the project paper.
