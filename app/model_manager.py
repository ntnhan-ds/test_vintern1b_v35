"""Model manager for official Vintern OCR model."""

from __future__ import annotations

from typing import Any

import torch

from .config import settings


class OCRModelManager:
    """Load and keep Vintern ready inside one CPU service."""

    def __init__(self) -> None:
        self._model: Any | None = None
        self._tokenizer: Any | None = None
        self._device: str = "cpu"
        self._torch_dtype: torch.dtype = torch.float32

    def get_vintern(self) -> tuple[Any, Any, str, torch.dtype]:
        """Load official 5CD-AI Vintern once and reuse it."""
        if self._model is None or self._tokenizer is None:
            from transformers import AutoModel, AutoTokenizer

            self._device = "cpu"
            self._torch_dtype = torch.float32

            # Vintern checkpoint uses Qwen2Tokenizer.
            # Do NOT force LlamaTokenizer.
            self._tokenizer = AutoTokenizer.from_pretrained(
                settings.VINTERN_MODEL_ID,
                trust_remote_code=True,
                use_fast=False,
            )

            self._model = AutoModel.from_pretrained(
                settings.VINTERN_MODEL_ID,
                torch_dtype=self._torch_dtype,
                low_cpu_mem_usage=True,
                trust_remote_code=True,
                use_flash_attn=False,
            ).eval().to(self._device)

        return (
            self._model,
            self._tokenizer,
            self._device,
            self._torch_dtype,
        )

    def warmup(self) -> None:
        """Warm up Vintern at service startup."""
        self.get_vintern()


model_manager = OCRModelManager()