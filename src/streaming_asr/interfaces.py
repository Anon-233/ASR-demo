from __future__ import annotations

from typing import Protocol

import numpy as np


class StreamingRecognizer(Protocol):
    def transcribe_chunk(self, chunk: np.ndarray, is_final: bool = False) -> str: ...

    def reset(self) -> None: ...


class PunctuationRestorer(Protocol):
    def punctuate(self, text: str) -> str: ...


class SpeakerIdentifier(Protocol):
    def identify(self, audio: np.ndarray) -> str: ...

