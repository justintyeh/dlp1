# Brain MRI Segmentation - UNet (PyTorch)

## Environment Setup

### Python

Python 3.8 or later is required.

### PyTorch (CUDA 12.x for RTX 5090)

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
```

Verify GPU access:

```bash
python -c "import torch; print(torch.cuda.is_available())"
```

### Dependencies

```bash
pip install -U medpy==0.4.0 scipy==1.10.1 scikit-image==0.19.3 numpy==1.20.0 tensorboard==2.14.0 setuptools==59.5.0 tqdm
```

> **Note:** The exact versions above match the ones pinned in `train.ipynb`. You may need to relax some version constraints depending on your Python version (e.g., `numpy>=1.21` for Python 3.10+).

## Dataset

Download the **LGGMRI** (kaggle_3m) dataset:

- Kaggle: <https://www.kaggle.com/datasets/mateuszbuda/lgg-mri-segmentation>
- Tsinghua cloud mirror (if provided by course staff)

Extract so that the `kaggle_3m` folder sits at `brain-seg/kaggle_3m` (i.e., as a sibling to the `pytorch/` directory):

```
brain-seg/
├── kaggle_3m/          # dataset root
│   ├── TCGA_CS_4941_...
│   │   ├── TCGA_CS_4941_..._0.tif
│   │   ├── TCGA_CS_4941_..._0_mask.tif
│   │   └── ...
│   └── ...
├── pytorch/
│   ├── unet.py
│   ├── train.ipynb
│   ├── inference.ipynb
│   └── ...
└── mindspore/
    └── ...
```

## Training

```bash
cd brain-seg/pytorch
jupyter notebook train.ipynb
```

Or run headless:

```bash
jupyter nbconvert --to script train.ipynb
python train.py
```

Training arguments are defined in the `Args` dataclass inside the notebook. Adjust `device`, `batch_size`, `epochs`, etc. as needed.

## Inference

After training completes (weights saved to `pytorch/weights/unet.pt`):

```bash
jupyter notebook inference.ipynb
```

Predictions are saved to `pytorch/predictions/` and a DSC distribution plot to `pytorch/dsc.png`.

## Monitoring

View TensorBoard logs during or after training:

```bash
tensorboard --logdir pytorch/logs
```
