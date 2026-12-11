# Captured experiment environment

These files record the runtime environment used by the Phase-3 experiment:

- `system.json`: Python/platform, CPU/RAM/disk, PyTorch/CUDA/cuDNN, GPU, and key package versions.
- `nvidia_smi.txt`: captured NVIDIA device/driver report.
- `pip_freeze.txt`: full installed Python package inventory.
- `env_vars.json`: selected runtime environment variables and cache/workspace paths.

The recorded run environment is Kaggle with Python 3.13.16, PyTorch 2.11.0+cu130, CUDA 13.0, and two NVIDIA Tesla T4 GPUs. These are historical environment records, not a guarantee that the same package builds remain available from current package indexes.

The environment-variable file contains configuration values and paths captured for reproducibility. It is not a secrets file. Do not add API keys, access tokens, or credentials to this directory.
