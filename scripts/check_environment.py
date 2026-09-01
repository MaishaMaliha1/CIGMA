#!/usr/bin/env python3
"""Print the runtime environment used for a CIGMA experiment."""
import platform
import torch
import torchvision
import transformers
import timm

print("Python:", platform.python_version())
print("PyTorch:", torch.__version__)
print("torchvision:", torchvision.__version__)
print("Transformers:", transformers.__version__)
print("timm:", timm.__version__)
print("CUDA available:", torch.cuda.is_available())
print("PyTorch CUDA:", torch.version.cuda)
if torch.cuda.is_available():
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        print(f"GPU {i}: {torch.cuda.get_device_name(i)} ({p.total_memory / 1024**3:.2f} GB)")
