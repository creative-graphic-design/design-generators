"""Training data and masking components for Flex-DM."""

import os

os.environ["NVIDIA_TF32_OVERRIDE"] = "0"

import torch  # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
