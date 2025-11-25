
#!/usr/bin/env bash
set -euo pipefail

# Install CUDA 12.1 wheels for torch/vision/audio, then the rest
pip install --extra-index-url https://download.pytorch.org/whl/cu121 \
  torch==2.4.0+cu121 torchvision==0.19.0+cu121 torchaudio==2.4.0+cu121

pip install -r requirements.txt
