# Brain Tumor Segmentation using SwinUNETR and Gradio

![Alt text](images/interface_1.png)
![Alt text](images/interface_2.png)

This project implements brain tumor segmentation using SwinUNETR for the BraTS 2021 dataset, with training scripts and a Gradio interface for visualization.

## Quick Start

After cloning the repo and navigating to the repo's directory

### Install Dependencies
```bash
pip install -r requirements.txt
```

### Training
```bash
python train.py --TARGET_DIR <DATA_DIRECTORY>
```

### Interface
```bash
python interface.py trained_model.pth
```
Then open `http://127.0.0.1:7860` in your browser.

## Project Structure

```
├── utils/              # Utility functions
├── dataset.py          # Dataset handling and transforms  
├── train.py          # Training script
├── interface.py        # Gradio interface
├── requirements.txt    # Dependencies
├── trained_model.pth   # Already-trained model weights
└── README.md
```

## Setup

### Kaggle API (Required for Training)
1. Get your API token from [Kaggle Settings](https://www.kaggle.com/settings)
2. Place `kaggle.json` in:
   - **Linux/Mac**: `~/.kaggle/kaggle.json`  
   - **Windows**: `C:\Users\<Username>\.kaggle\kaggle.json`
3. Set permissions (Linux/Mac): `chmod 600 ~/.kaggle/kaggle.json`

## Training

### Basic Usage
```bash
python train.py --TARGET_DIR <DATA_DIRECTORY>
```

### Common Parameters
```bash
python train.py \
    --epochs <EPOCHS> \
    --lr <LEARNING_RATE> \
    --TARGET_DIR <DATA_DIRECTORY> \
    --DATASET_PATH <KAGGLE_DATASET_PATH> \
    --checkpoint_dir <CHECKPOINT_DIR>
```

### Parameters
| Parameter | Default | Description |
|-----------|---------|-------------|
| `--checkpoint_dir` | "./" | Directory to save checkpoints |
| `--epochs` | 200 | Number of training epochs |
| `--lr` | 1e-4 | Learning rate |
| `--TARGET_DIR` | "./" | Dataset download directory |

The script will:
1. Download BraTS 2021 dataset from Kaggle
2. Train SwinUNETR model with 4 input channels (FLAIR, T1, T1CE, T2)
3. Save best model based on Dice coefficient
4. Validate every 10 epochs

## Interface

### Running the Interface
```bash
python interface.py path/to/model.pth
```

### Using Pre-trained Model
```bash
python interface.py trained_model.pth
```

### Interface Features
1. Upload 4 MRI files (.nii or .nii.gz): FLAIR, T1, T1CE, T2
2. Click "Run Segmentation" 
3. Use slider to browse brain slices with segmentation overlay

Access at: `http://127.0.0.1:7860`

## Input Requirements

- **Format**: NIfTI files (.nii or .nii.gz)
- **Modalities**: FLAIR, T1, T1CE, T2 (all 4 required)
- **Same patient**: All files should be from the same scan session

## Troubleshooting

**Kaggle Authentication Error**: Check kaggle.json file location and permissions

**Missing Files In The Interface**: Ensure all 4 MRI modalities are uploaded

## Requirements

- Python 3.8+
- CUDA-compatible GPU (recommended)
- 20GB+ RAM
- ~100GB storage for dataset

## An Overview On The BraTS 2021 Task 1 Dataset

[Link to the dataset](https://www.kaggle.com/datasets/vietanh21/brats-2021-task-1-dataset)

### Overview
The **BraTS 2021 Task 1 Dataset** (RSNA-ASNR-MICCAI Brain Tumor Segmentation) is a multi-institutional, multi-parametric MRI (mpMRI) dataset focused on **glioma tumor segmentation**. It contains preprocessed 3D brain scans along with expert-annotated segmentation labels.

This dataset is intended for training and evaluating models on **automatic brain tumor segmentation**, particularly of:
- Enhancing tumor (ET)
- Tumor core (TC)
- Whole tumor (WT)

![Alt text](images/Segmentaion_Classes.png)

---

### Dataset Structure

Each subject folder contains five NIfTI-format (`.nii.gz`) volumes:

- `*_t1.nii.gz` → T1-weighted image  
- `*_t1ce.nii.gz` → Contrast-enhanced T1-weighted image  
- `*_t2.nii.gz` → T2-weighted image  
- `*_flair.nii.gz` → T2-FLAIR image  
- `*_seg.nii.gz` → Segmentation mask

Example folder layout:

```text
BraTS2021_Task1/
├── BraTS2021_00001/
│   ├── BraTS2021_00001_t1.nii.gz
│   ├── BraTS2021_00001_t1ce.nii.gz
│   ├── BraTS2021_00001_t2.nii.gz
│   ├── BraTS2021_00001_flair.nii.gz
│   └── BraTS2021_00001_seg.nii.gz
├── BraTS2021_00002/
│   └── ...
└── ...
```