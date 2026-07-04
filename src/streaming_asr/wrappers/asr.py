from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from streaming_asr.constants import DEFAULT_ASR_MODEL_DIR
from streaming_asr.utils import ensure_model_path, suppress_model_startup_noise


@dataclass
class StreamingAsrWrapper:
    model_path: str = str(DEFAULT_ASR_MODEL_DIR)
    device: str = "cpu"
    chunk_size: list[int] = field(default_factory=lambda: [0, 10, 5])
    encoder_chunk_look_back: int = 4
    decoder_chunk_look_back: int = 1

    def __post_init__(self) -> None:
        from funasr import AutoModel

        with suppress_model_startup_noise():
            self.model = AutoModel(
                model=ensure_model_path(self.model_path),
                device=self.device,
                disable_update=True,
                disable_pbar=True,
            )
        self.cache: dict = {}

    def reset(self) -> None:
        self.cache = {}

    def transcribe_chunk(self, chunk: np.ndarray, is_final: bool = False) -> str:
        result = self.model.generate(
            input=np.asarray(chunk, dtype=np.float32),
            cache=self.cache,
            is_final=is_final,
            chunk_size=self.chunk_size,
            encoder_chunk_look_back=self.encoder_chunk_look_back,
            decoder_chunk_look_back=self.decoder_chunk_look_back,
        )
        if not result:
            return ""
        return str(result[0].get("text", ""))
