from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path

from streaming_asr.constants import (
    DEFAULT_ASR_MODEL_DIR,
    DEFAULT_ASR_REMOTE_MODEL,
    DEFAULT_PUNC_MODEL_DIR,
    DEFAULT_PUNC_REMOTE_MODEL,
    DEFAULT_SPEAKER_MODEL_DIR,
    DEFAULT_SPEAKER_REMOTE_MODEL,
)

Downloader = Callable[[str, str], str]

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_ROOT = Path(os.environ.get("ASR_MODEL_ROOT", PROJECT_ROOT / "models")).expanduser().resolve()


class ModelRepository:
    def __init__(self, model_root: Path = DEFAULT_MODEL_ROOT, downloader: Downloader | None = None) -> None:
        self.model_root = Path(model_root).expanduser().resolve()
        self.downloader = downloader or self._download

    def resolve(self, model_ref: str) -> str:
        default = self._default_model(model_ref)
        if default is not None:
            remote_id, directory_name = default
            return self._resolve_remote(remote_id, self.model_root / directory_name)

        local_path = Path(model_ref).expanduser()
        if local_path.exists() or self._looks_like_local_path(model_ref):
            if not local_path.exists():
                raise FileNotFoundError(f"Local model path does not exist: {local_path}")
            return str(local_path.resolve())

        directory_name = model_ref.replace("/", "--")
        return self._resolve_remote(model_ref, self.model_root / "external" / directory_name)

    def _resolve_remote(self, remote_id: str, target: Path) -> str:
        if self._is_complete(target):
            return str(target)
        target.parent.mkdir(parents=True, exist_ok=True)
        return str(Path(self.downloader(remote_id, str(target))).resolve())

    @staticmethod
    def _is_complete(target: Path) -> bool:
        if not (target / "config.yaml").is_file():
            return False
        weight_patterns = ("*.pt", "*.bin", "*.safetensors", "*.onnx")
        return any(next(target.rglob(pattern), None) is not None for pattern in weight_patterns)

    @staticmethod
    def _looks_like_local_path(model_ref: str) -> bool:
        return Path(model_ref).is_absolute() or model_ref.startswith(("./", "../", "~"))

    @staticmethod
    def _default_model(model_ref: str) -> tuple[str, str] | None:
        mapping = {
            str(DEFAULT_ASR_MODEL_DIR): (DEFAULT_ASR_REMOTE_MODEL, DEFAULT_ASR_MODEL_DIR.name),
            DEFAULT_ASR_REMOTE_MODEL: (DEFAULT_ASR_REMOTE_MODEL, DEFAULT_ASR_MODEL_DIR.name),
            str(DEFAULT_PUNC_MODEL_DIR): (DEFAULT_PUNC_REMOTE_MODEL, DEFAULT_PUNC_MODEL_DIR.name),
            DEFAULT_PUNC_REMOTE_MODEL: (DEFAULT_PUNC_REMOTE_MODEL, DEFAULT_PUNC_MODEL_DIR.name),
            str(DEFAULT_SPEAKER_MODEL_DIR): (DEFAULT_SPEAKER_REMOTE_MODEL, DEFAULT_SPEAKER_MODEL_DIR.name),
            DEFAULT_SPEAKER_REMOTE_MODEL: (DEFAULT_SPEAKER_REMOTE_MODEL, DEFAULT_SPEAKER_MODEL_DIR.name),
        }
        return mapping.get(model_ref)

    @staticmethod
    def _download(model_id: str, local_dir: str) -> str:
        from modelscope import snapshot_download

        return snapshot_download(model_id, local_dir=local_dir)

