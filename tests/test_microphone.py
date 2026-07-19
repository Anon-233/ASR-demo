from __future__ import annotations

import sys
from types import SimpleNamespace

from streaming_asr.microphone import AudioInputDevice, list_input_devices


def test_list_input_devices_returns_structured_input_capable_devices(monkeypatch) -> None:
    devices = [
        {"name": "Output only", "max_input_channels": 0, "default_samplerate": 48_000},
        {"name": "USB Mic", "max_input_channels": 2, "default_samplerate": 48_000},
        {"name": "MacBook Mic", "max_input_channels": 1, "default_samplerate": 44_100},
    ]
    sounddevice = SimpleNamespace(query_devices=lambda: devices, default=SimpleNamespace(device=(2, 0)))
    monkeypatch.setitem(sys.modules, "sounddevice", sounddevice)

    assert list_input_devices() == [
        AudioInputDevice(index=1, name="USB Mic", input_channels=2, default_sample_rate=48_000.0, is_default=False),
        AudioInputDevice(index=2, name="MacBook Mic", input_channels=1, default_sample_rate=44_100.0, is_default=True),
    ]
