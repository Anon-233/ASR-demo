from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from streaming_asr.pipeline import StreamUpdate


class SessionState(str, Enum):
    STOPPED = "stopped"
    STARTING = "starting"
    LOADING = "loading"
    RUNNING = "running"
    STOPPING = "stopping"
    FAILED = "failed"


@dataclass(frozen=True)
class StateChanged:
    previous: SessionState
    current: SessionState


@dataclass(frozen=True)
class TranscriptUpdated:
    update: StreamUpdate


@dataclass(frozen=True)
class AudioLevelChanged:
    rms: float


@dataclass(frozen=True)
class AudioDropped:
    blocks: int


@dataclass(frozen=True)
class SessionWarning:
    message: str


@dataclass(frozen=True)
class SessionError:
    message: str
    exception_type: str


BackendEvent = StateChanged | TranscriptUpdated | AudioLevelChanged | AudioDropped | SessionWarning | SessionError
