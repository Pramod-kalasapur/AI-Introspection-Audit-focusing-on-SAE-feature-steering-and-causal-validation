"""
Model Loader — GPU + Gemma-2-2B
================================
"""

import torch
import warnings
from transformer_lens import HookedTransformer
from typing import Optional
import logging
from colorama import Fore, Style

# Suppress deprecation warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", message=".*torch_dtype.*")
warnings.filterwarnings("ignore", message=".*center_unembed.*")
warnings.filterwarnings("ignore", message=".*reduced precision.*")

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ModelLoader:
    """Loads Gemma-2-2B with full hook access on GPU."""

    def __init__(self,
                 model_name: str = "gemma-2-2b",
                 device    : str = "cuda",
                 dtype     : str = "float16"):

        self.model_name = model_name
        self.device     = device
        self.dtype_str  = dtype
        self.model: Optional[HookedTransformer] = None

    def load(self) -> HookedTransformer:
        """Load the model."""

        print(f"\n{Fore.CYAN}{'='*60}{Style.RESET_ALL}")
        print(f"{Fore.CYAN}Loading: {self.model_name}{Style.RESET_ALL}")
        print(f"{Fore.CYAN}{'='*60}{Style.RESET_ALL}")

        # Check GPU
        if self.device == "cuda":
            if torch.cuda.is_available():
                gpu_name = torch.cuda.get_device_name(0)
                vram     = torch.cuda.get_device_properties(0).total_memory / 1e9
                print(f"\n  {Fore.GREEN}GPU : {gpu_name}{Style.RESET_ALL}")
                print(f"  VRAM: {vram:.1f} GB")
                dtype = torch.float16
            else:
                print(f"\n  {Fore.YELLOW}No GPU found — switching to CPU + float32{Style.RESET_ALL}")
                self.device  = "cpu"
                self.dtype_str = "float32"
                dtype = torch.float32
        else:
            dtype = torch.float32

        print(f"  Device: {self.device}")
        print(f"  Dtype : {dtype}")
        print(f"\n{Fore.GREEN}Loading model weights... (2-5 min first time){Style.RESET_ALL}\n")

        try:
            self.model = HookedTransformer.from_pretrained(
                self.model_name,
                device=self.device,
                dtype=dtype,
                center_unembed=False,
            )

            self._print_info()
            return self.model

        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise

    def _print_info(self):
        """Display model info."""
        if self.model is None:
            return

        cfg = self.model.cfg
        print(f"\n{Fore.GREEN}Model loaded!{Style.RESET_ALL}")
        print(f"\n  Layers          : {cfg.n_layers}")
        print(f"  Hidden Dimension: {cfg.d_model}")
        print(f"  Attention Heads : {cfg.n_heads}")
        print(f"  Vocab Size      : {cfg.d_vocab}")

        if self.device == "cuda":
            used = torch.cuda.memory_allocated() / 1e9
            print(f"  VRAM Used       : {used:.2f} GB")

    def verify(self) -> bool:
        """Quick test generation."""
        if self.model is None:
            return False

        print(f"\n{Fore.YELLOW}Verifying model output...{Style.RESET_ALL}")
        try:
            out = self.model.generate("The capital of France is", max_new_tokens=5)
            print(f"  {Fore.GREEN}Test output: {out}{Style.RESET_ALL}")
            return True
        except Exception as e:
            logger.error(f"Verification failed: {e}")
            return False

    def get_residual_stream_hook(self, layer: int, pos: str = "post") -> str:
        return f"blocks.{layer}.hook_resid_{pos}"