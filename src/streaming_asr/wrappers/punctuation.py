from __future__ import annotations

from dataclasses import dataclass

from streaming_asr.constants import DEFAULT_PUNC_MODEL_DIR
from streaming_asr.utils import ensure_model_path, suppress_model_startup_noise


@dataclass
class PunctuationWrapper:
    model_path: str = str(DEFAULT_PUNC_MODEL_DIR)
    device: str = "cpu"

    def __post_init__(self) -> None:
        from funasr import AutoModel

        with suppress_model_startup_noise():
            self.model = AutoModel(
                model=ensure_model_path(self.model_path),
                device=self.device,
                disable_update=True,
                disable_pbar=True,
            )

    def punctuate(self, text: str) -> str:
        stripped = text.strip()
        if not stripped:
            return ""

        result = self.model.generate(input=stripped)
        if not result:
            return stripped
        return str(result[0].get("text", stripped))
