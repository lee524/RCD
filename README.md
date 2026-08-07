# RCD

Reciprocal Correlation Distillation (RCD) for cross-architecture knowledge distillation.

## Install

```bash
pip install -r requirements.txt
```

Install a CUDA-enabled PyTorch build appropriate for your machine first if needed.

## Data

Prepare **CIFAR-100** or **ImageNet-1K** locally and pass the dataset root as the first argument to `train.py`.

Data layout and teacher checkpoints follow **OFA-KD**:
https://github.com/Hao840/OFAKD

## License

Research-only / non-commercial academic use. See `LICENSE`.
