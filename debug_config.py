#!/usr/bin/env python
import sys
print("step 1: start", flush=True)

print("step 2: import torch", flush=True)
import torch
print(f"step 3: torch loaded ({torch.__version__})", flush=True)

print("step 4: import pathlib", flush=True)
from pathlib import Path
print("step 5: pathlib loaded", flush=True)

print("step 6: creating paths", flush=True)
PROJECT_ROOT = Path(__file__).parent
DATA_DIR     = PROJECT_ROOT / "data"
print(f"step 7: paths created ({DATA_DIR})", flush=True)

print("step 8: mkdir", flush=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)
print("step 9: mkdir done", flush=True)

print("step 10: creating dicts", flush=True)
MODEL_CONFIG = {"model": "gpt2"}
SAE_CONFIG = {"release": "gpt2"}
print("step 11: dicts created", flush=True)

print("SUCCESS", flush=True)
