from __future__ import annotations

import argparse
import contextlib
import io
import logging
import os
from pathlib import Path
from typing import Iterable

import numpy as np

from streaming_asr.constants import (
    DEFAULT_ASR_MODEL_DIR,
    DEFAULT_ASR_REMOTE_MODEL,
    DEFAULT_PUNC_MODEL_DIR,
    DEFAULT_PUNC_REMOTE_MODEL,
    DEFAULT_SPEAKER_MODEL_DIR,
    DEFAULT_SPEAKER_REMOTE_MODEL,
)


def normalize_proxy(value: str) -> str:
    if "://" in value:
        return value
    return f"socks5h://{value}"


def apply_proxy(proxy: str | None) -> None:
    if proxy is None:
        return

    normalized = normalize_proxy(proxy)
    for key in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
        os.environ[key] = normalized
        os.environ[key.lower()] = normalized


def chunk_stride_samples(chunk_size: list[int]) -> int:
    # FunASR's streaming example defines chunk_stride = chunk_size[1] * 960.
    return chunk_size[1] * 960


def append_delta(previous: str, current: str) -> tuple[str, str]:
    if not current:
        return "", previous
    if current == previous:
        return "", previous
    if current.startswith(previous):
        return current[len(previous) :], current
    return current, current


def iter_audio_chunks(audio: np.ndarray, chunk_size: int) -> Iterable[np.ndarray]:
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0")

    for start in range(0, len(audio), chunk_size):
        chunk = audio[start : start + chunk_size]
        if len(chunk) < chunk_size:
            chunk = np.pad(chunk, (0, chunk_size - len(chunk)))
        yield chunk.astype(np.float32, copy=False)


def parse_chunk_size(value: str) -> list[int]:
    parts = [int(part.strip()) for part in value.split(",")]
    if len(parts) != 3:
        raise argparse.ArgumentTypeError("chunk size must contain three comma-separated integers, e.g. 0,10,5")
    return parts


def parse_input_device(value: str | None) -> int | str | None:
    if value is None:
        return None
    try:
        return int(value)
    except ValueError:
        return value


def resolve_device(device: str) -> str:
    if device != "auto":
        return device

    import torch

    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda:0"
    return "cpu"


def ensure_model_path(model: str, remote_model: str | None = None, local_dir: Path | None = None) -> str:
    model_path = Path(model)
    if model_path.exists():
        return str(model_path)

    if remote_model is None or local_dir is None:
        remote_model, local_dir = default_remote_for_model(model)
        if remote_model is None or local_dir is None:
            return model

    if model == str(local_dir):
        from modelscope import snapshot_download

        local_dir.parent.mkdir(parents=True, exist_ok=True)
        return snapshot_download(remote_model, local_dir=str(local_dir))

    return model


def default_remote_for_model(model: str) -> tuple[str | None, Path | None]:
    mapping = {
        str(DEFAULT_ASR_MODEL_DIR): (DEFAULT_ASR_REMOTE_MODEL, DEFAULT_ASR_MODEL_DIR),
        str(DEFAULT_PUNC_MODEL_DIR): (DEFAULT_PUNC_REMOTE_MODEL, DEFAULT_PUNC_MODEL_DIR),
        str(DEFAULT_SPEAKER_MODEL_DIR): (DEFAULT_SPEAKER_REMOTE_MODEL, DEFAULT_SPEAKER_MODEL_DIR),
    }
    return mapping.get(model, (None, None))


def rms(audio: np.ndarray) -> float:
    data = np.asarray(audio, dtype=np.float32).reshape(-1)
    if data.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(data))))


@contextlib.contextmanager
def suppress_model_startup_noise():
    previous_disable_level = logging.root.manager.disable
    logging.disable(logging.CRITICAL)
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        try:
            yield
        finally:
            logging.disable(previous_disable_level)
