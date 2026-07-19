"""Realtime ASR backend with terminal adapters."""

from streaming_asr.events import (
    AudioDropped,
    AudioLevelChanged,
    BackendEvent,
    SessionError,
    SessionState,
    SessionWarning,
    StateChanged,
    TranscriptUpdated,
)
from streaming_asr.microphone import AudioInputDevice, list_input_devices
from streaming_asr.pipeline import FinalTranscript, StreamConfig, StreamUpdate
from streaming_asr.session import AsrSession

__all__ = [
    "AsrSession",
    "AudioDropped",
    "AudioInputDevice",
    "AudioLevelChanged",
    "BackendEvent",
    "FinalTranscript",
    "SessionError",
    "SessionState",
    "SessionWarning",
    "StateChanged",
    "StreamConfig",
    "StreamUpdate",
    "TranscriptUpdated",
    "list_input_devices",
]
