"""
SAE Loader — Gemma Scope (GPU)
===============================
"""

import torch
import warnings
from sae_lens import SAE
from typing import Optional
import logging
from colorama import Fore, Style

# Suppress deprecation warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", message=".*torch_dtype.*")

logger = logging.getLogger(__name__)


class SAELoader:
    """Loads Google Gemma Scope SAEs."""

    def __init__(self,
                 release      : str = "gemma-scope-2b-pt-res",
                 target_layer : int = 20,
                 sae_id       : str = "layer_20/width_16k/canonical",
                 device       : str = "cuda"):

        self.release      = release
        self.target_layer = target_layer
        self.sae_id       = sae_id
        self.device       = device
        self.sae: Optional[SAE] = None

    def load(self) -> SAE:
        """Load SAE weights from Gemma Scope."""

        print(f"\n{Fore.CYAN}{'='*60}{Style.RESET_ALL}")
        print(f"{Fore.CYAN}Loading SAE — Layer {self.target_layer}{Style.RESET_ALL}")
        print(f"{Fore.CYAN}{'='*60}{Style.RESET_ALL}")
        print(f"\n  Release : {self.release}")
        print(f"  SAE ID  : {self.sae_id}")
        print(f"\n{Fore.GREEN}Downloading SAE... (~2GB first time){Style.RESET_ALL}\n")

        try:
            self.sae, cfg_dict, sparsity = SAE.from_pretrained(
                release=self.release,
                sae_id=self.sae_id,
                device=self.device,
            )
            self._print_info()
            return self.sae

        except Exception as e:
            logger.error(f"SAE load failed: {e}")
            raise

    def _print_info(self):
        if self.sae is None:
            return
        cfg = self.sae.cfg
        print(f"{Fore.GREEN}SAE loaded!{Style.RESET_ALL}")
        print(f"\n  Input Dim  : {cfg.d_in}")
        print(f"  Features   : {cfg.d_sae}")
        print(f"  Expansion  : {cfg.d_sae / cfg.d_in:.1f}x")

    def get_feature_vector(self, feature_id: int) -> torch.Tensor:
        """Get steering vector for a feature."""
        if self.sae is None:
            raise ValueError("SAE not loaded!")
        return self.sae.W_dec[feature_id].detach().clone()