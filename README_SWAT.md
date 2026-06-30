# SWaT Anomaly Setup

This repo now supports the SWaT anomaly detection pipeline with a local preprocessing step and checkpoint-based training/evaluation.

## 1) Environment setup

From the repo root:

```bash
bash setup_env.sh
```

If you prefer to create the environment manually, install the packages from `requirements.txt` in a Python 3.7+ environment.

## 2) Preprocess SWaT

Place the raw spreadsheets in the repo root or pass explicit paths:

- `SWaT_Dataset_Normal_v1_wo_header.xlsx`
- `SWaT_Dataset_Attack_v0_wo_header.xlsx`

Then run:

```bash
python prepare_swat_data.py --normal-xlsx SWaT_Dataset_Normal_v1_wo_header.xlsx --attack-xlsx SWaT_Dataset_Attack_v0_wo_header.xlsx --output-dir datasets/anomaly/swat
```

This writes:

- `datasets/anomaly/swat/train.csv`
- `datasets/anomaly/swat/test.csv`
- `datasets/anomaly/swat/labels.csv`
- `datasets/anomaly/swat/scaler.pkl`
- `datasets/anomaly/swat/metadata.json`

## 3) Train on SWaT

Use the provided config:

```bash
python train_anom.py --config configs/swat.yaml
```

The script saves a checkpoint under:

```text
training/anomaly/swat_run/checkpoint.pt
```

## 4) Evaluate / test the trained model

Run the checkpoint-based evaluation command:

```bash
python run_anom.py --config configs/swat.yaml --checkpoint training/anomaly/swat_run/checkpoint.pt
```

## 5) Notes

- All paths are relative to the repo root.
- The preprocessing step uses `StandardScaler` fit on the normal-only training split.
- The attack labels are converted to binary form with `0 = normal` and `1 = attack`.
- The SWaT spreadsheets are treated as headerless inputs and the preprocessing script infers the timestamp and label columns.
- Update `device` in `configs/swat.yaml` if you want to target a different GPU or run on CPU.
- The anomaly training script still uses the repo's existing model architecture and evaluation logic; only the data loading, config handling, and checkpointing were added for SWaT.
