# WDR-YOLOv8

Code for **WDR-YOLOv8: lightweight steel surface defect detection with multifrequency feature enhancement and multiscale fusion**.

## Installation

### Requirements

- Windows with an NVIDIA GPU and a compatible driver
- Conda
- Python 3.11.17, PyTorch 2.9.1 with CUDA 12.8, and torchvision 0.24.1 with CUDA 12.8
- Other Python dependencies listed in `requirements.txt`

### Steps

1. Clone the repository and enter its directory:

   ```powershell
   git clone https://github.com/woyaoshangszu-dev/WDR-YOLO.git
   cd WDR-YOLO
   ```

2. Create one Conda environment and install the GPU packages:

   ```powershell
   conda create -n pyttorch python=3.11.17 -y
   conda activate pyttorch
   python -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
   python -m pip install -r requirements.txt
   ```

3. Check the installation:

   ```powershell
   python -c "import torch, torchvision; print(torch.__version__, torchvision.__version__, torch.cuda.is_available())"
   python tests/smoke_test.py
   ```

   The version check should print `2.9.1+cu128`, `0.24.1+cu128`, and `True`. Run the project scripts from the repository root. The scripts use the bundled `vendor/ultralytics`; do not replace it with another Ultralytics installation.

4. Obtain NEU-DET and GC10-DET from their original sources. See `data/DATASET_ACCESS.md`. The dataset images are not included in the Git repository. Use `prepare_data.py` to verify and copy an existing YOLO-format dataset, or `convert_gc10det.py` for the matching original GC10-DET JPG/XML files. The recorded split filenames and hashes are in `splits/`.

## Files and directories

| Path | Contents |
| --- | --- |
| `checkpoints/` | Exported tensor-only model weights and their manifest. |
| `configs/models/` | Model architectures, including the final WDR-YOLOv8 and ablation variants. |
| `configs/data/` | Dataset configuration files. |
| `configs/training/` | Training settings. |
| `data/` | Local NEU-DET and GC10-DET image/label directories; excluded from Git. |
| `docs/` | File mapping, provenance, reproducibility notes, and audit records. |
| `results/` | Historical experiment summaries and release verification metrics. |
| `splits/` | Exact dataset split manifests and file hashes. |
| `tests/` | Installation and model smoke checks. |
| `vendor/ultralytics/` | Bundled Ultralytics implementation and the WTConv, DWR, and RepDetectReg modules. |
| `wdr/` | Local runtime and checkpoint-loading helpers. |
| `train.py` | Train a model from a YAML configuration. |
| `evaluate.py` | Evaluate a saved checkpoint. |
| `predict.py` | Run image prediction. |
| `benchmark.py` | Measure model forward-pass throughput. |
| `prepare_data.py`, `convert_gc10det.py` | Verify or prepare the recorded datasets. |
| `requirements.txt` | Pinned Python dependencies. |
| `SHA256SUMS.txt` | SHA-256 checksums for released files. |
