# FastMRI Diffusion Sampling

Score-based diffusion model for MRI reconstruction using FastMRI dataset.

## Overview

This project implements a score-based generative model (NCSN++) for reconstructing MRI images from the FastMRI dataset. It uses stochastic differential equations (SDEs) for the diffusion process and supports both single-coil and multi-coil MRI data.

## Requirements

- Python 3.8+
- CUDA 10.2+ or 11.8+ (for GPU support)
- See `requirements.txt` for Python packages

## Setup

### 1. Clone the repository

```bash
git clone https://github.com/shiru2/fastmri-diffusion-sampling.git
cd fastmri-diffusion-sampling
```

### 2. Create virtual environment

```bash
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or
venv\Scripts\activate  # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

For PyTorch installation with CUDA support:
```bash
# CUDA 11.8
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# CUDA 12.1
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# CPU only
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
```

### 4. Prepare FastMRI dataset

Download the FastMRI dataset from https://fastmri.org/ (registration required).

Place the dataset in:
```
Score-base-inference/data/fastmri/fastmri_processed/
```

## Training

### Quick Start

```bash
cd Score-base-inference
bash ../train.sh
```

### Full Command

```bash
export CUDA_VISIBLE_DEVICES=0  # Set GPU device

cd Score-base-inference

python main_fastmri.py \
  --config=configs/ve/fastmri_knee_320_ncsnpp_continuous_local.py \
  --eval_folder=eval/fastmri_knee_320_local \
  --mode='train' \
  --workdir=workdir/fastmri_knee_320_local
```

### Command Options

| Option | Description | Example |
|--------|-------------|---------|
| `--config` | Configuration file path | `configs/ve/fastmri_knee_320_ncsnpp_continuous_local.py` |
| `--mode` | Execution mode | `train`, `train_regression`, `eval` |
| `--workdir` | Directory for checkpoints and logs | `workdir/fastmri_knee_320_local` |
| `--eval_folder` | Directory for evaluation results | `eval/fastmri_knee_320_local` |

## Configuration

Main configuration file: `Score-base-inference/configs/ve/fastmri_knee_320_ncsnpp_continuous_local.py`

Key parameters:
- `training.batch_size`: Batch size (default: 4)
- `training.epochs`: Number of epochs (default: 10)
- `model.nf`: Base feature channels (default: 64)
- `data.image_size`: Image size (default: 320)

## Monitoring Training

### View logs

```bash
tail -f Score-base-inference/workdir/fastmri_knee_320_local/stdout.txt
```

### TensorBoard

```bash
tensorboard --logdir=Score-base-inference/workdir/fastmri_knee_320_local/tensorboard
```

Then open http://localhost:6006 in your browser.

## Output Structure

```
Score-base-inference/workdir/fastmri_knee_320_local/
├── stdout.txt                 # Training logs
├── tensorboard/              # TensorBoard logs
├── checkpoints/              # Model checkpoints
│   ├── checkpoint_1.pth
│   └── ...
├── checkpoints-meta/         # Latest checkpoint for resuming
└── samples/                  # Generated samples
    ├── iter_1/
    │   ├── sample.png
    │   └── sample.np
    └── ...
```

## Troubleshooting

### GPU Memory Issues

If you encounter "CUDA out of memory" errors, reduce the batch size in the config file:
```python
training.batch_size = 2  # Reduce from 4 to 2
```

### Dataset Not Found

Make sure the dataset path is correctly set in the config file:
```python
data.root = './data/fastmri/fastmri_processed'  # Adjust to your path
```

## Citation

If you use this code in your research, please cite:

```bibtex
@article{song2021scorebased,
  title={Score-Based Generative Modeling through Stochastic Differential Equations},
  author={Song, Yang and Sohl-Dickstein, Jascha and Kingma, Diederik P and Kumar, Abhishek and Ermon, Stefano and Poole, Ben},
  year={2021}
}
```

## License

This project is licensed under the Apache License 2.0. See LICENSE file for details.