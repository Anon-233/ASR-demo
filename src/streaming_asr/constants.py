from __future__ import annotations

from pathlib import Path

DEFAULT_ASR_REMOTE_MODEL = "paraformer-zh-streaming"
DEFAULT_ASR_MODEL_DIR = Path("models/paraformer-zh-streaming")

DEFAULT_PUNC_REMOTE_MODEL = "iic/punc_ct-transformer_zh-cn-common-vocab272727-pytorch"
DEFAULT_PUNC_MODEL_DIR = Path("models/ct-punc")

DEFAULT_SPEAKER_REMOTE_MODEL = "iic/speech_campplus_sv_zh-cn_16k-common"
DEFAULT_SPEAKER_MODEL_DIR = Path("models/cam++")

DEFAULT_CHUNK_SIZE = [0, 10, 5]
DEFAULT_SAMPLE_RATE = 16_000
DEFAULT_PROXY = "socks5h://127.0.0.1:10808"
DEFAULT_DEVICE = "auto"

