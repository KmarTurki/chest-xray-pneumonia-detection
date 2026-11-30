# pneumonia-cnn-comparison

A research comparison of three Convolutional Neural Network (CNN) training approaches for binary chest X-ray classification (`NORMAL` vs `PNEUMONIA`), using the Kaggle dataset [paultimothymooney/chest-xray-pneumonia](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia).

## Training Approaches

1. **Approach A: Custom CNN From Scratch (Ablation Study)**  
   Build a custom modular CNN architecture from scratch and improve it systematically one hyperparameter at a time (varying convolutional layers, filter counts, dense units, dropout, and batch normalization).

2. **Approach B: Transfer Learning (ImageNet Pretrained)**  
   Utilize established architectures pretrained on ImageNet (e.g., ResNet, DenseNet), evaluating feature extraction (frozen backbone), partial fine-tuning, and full fine-tuning.

3. **Approach C: In-Domain Pretrained Model (TorchXRayVision)**  
   Leverage domain-specific representations from models pretrained on large chest radiograph datasets (via `torchxrayvision`) adapted for binary classification.

---

## Folder Structure

```
pneumonia-cnn-comparison/
├── data/                      # Chest X-ray data (empty with .gitkeep; contents gitignored)
├── src/
│   ├── __init__.py
│   ├── data.py                # Dataset loading, stratified split, transforms
│   ├── evaluate.py            # Metrics, confusion matrix, ROC-AUC, Grad-CAM
│   ├── utils.py               # Seed setting, logging, experiment CSV tracking
│   └── models/
│       ├── __init__.py
│       ├── custom_cnn.py      # Approach A: Custom CNN architecture
│       ├── transfer.py        # Approach B: ImageNet transfer learning
│       └── pretrained_cxr.py  # Approach C: TorchXRayVision domain model
├── notebooks/
│   ├── 00_eda.ipynb           # Exploratory data analysis
│   ├── A_scratch.ipynb        # Approach A experiments
│   ├── B_transfer.ipynb       # Approach B experiments
│   ├── C_domain.ipynb         # Approach C experiments
│   └── D_comparison.ipynb     # Comparative evaluation and synthesis
├── configs/
│   └── base.yaml              # Shared baseline configurations
├── results/
│   ├── experiments.csv        # Systematic record of experimental runs
│   ├── figures/               # Saved plots, ROC curves, Grad-CAM visuals
│   └── models/                # Trained model checkpoints
├── report/                    # Final report and presentation assets
├── requirements.txt           # Project dependencies
├── .gitignore
└── README.md
```

---

## Setup Instructions

### 1. Create and Activate Virtual Environment

```bash
# Windows
python -m venv .venv
.venv\Scripts\activate

# Linux / macOS
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Register Jupyter Kernel

```bash
python -m ipykernel install --user --name pneumonia-cnn --display-name "Python (pneumonia-cnn)"
```

---

## Dataset Acquisition

The dataset is hosted on Kaggle: [Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia).

To download using the Kaggle API CLI (requires `kaggle.json` configured in `~/.kaggle/`):

```bash
kaggle datasets download -d paultimothymooney/chest-xray-pneumonia -p data/
unzip data/chest-xray-pneumonia.zip -d data/chest_xray/
```

> **Note:** Dataset downloading and unpacking should be performed separately.

---

## Fixed Experimental Protocol

To ensure rigorous and fair comparison across all three approaches, the following parameters remain constant:

- **Random Seed:** `42` (applied to Python `random`, `numpy`, PyTorch CPU and CUDA).
- **Dataset Split:** Stratified split allocating 20% of data to validation (`val_split: 0.2`).
- **Input Preprocessing:** Resize to $224 \times 224$ pixels, normalized using domain/backbone standard channel statistics.
- **Batch Size:** `32`.
- **Evaluation Metrics:**
  - Accuracy
  - Precision
  - Recall (Sensitivity)
  - Specificity
  - F1-Score
  - ROC-AUC
