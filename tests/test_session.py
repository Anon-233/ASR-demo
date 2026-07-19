from __future__ import annotations

import threading

from streaming_asr.events import (
    AudioDropped,
    AudioLevelChanged,
    SessionError,
    SessionState,
    SessionWarning,
    StateChanged,
    TranscriptUpdated,
)
from streaming_asr.pipeline import FinalTranscript, StreamConfig, StreamUpdate
from streaming_asr.session import AsrSession


def test_session_runs_in_background_emits_updates_and_stops() -> None:
    stream_started = threading.Event()

    class Runtime:
        def load_pipeline(self, config):
            del config
            return object()

        def stream(self, config, pipeline, input_device, stop_event, telemetry, max_runtime_sec):
            del config, pipeline, input_device, telemetry, max_runtime_sec
            stream_started.set()
            yield StreamUpdate(delta="你好")
            assert stop_event.wait(timeout=1)

    config = StreamConfig(model="unused", device="cpu")
    session = AsrSession(config, runtime=Runtime())
    events = []
    session.subscribe(events.append)

    session.start()
    assert stream_started.wait(timeout=1)
    session.stop()

    assert session.wait(timeout=1)
    assert [event.current for event in events if isinstance(event, StateChanged)] == [
        SessionState.STARTING,
        SessionState.LOADING,
        SessionState.RUNNING,
        SessionState.STOPPING,
        SessionState.STOPPED,
    ]
    assert [event.update.delta for event in events if isinstance(event, TranscriptUpdated)] == ["你好"]
    assert session.state is SessionState.STOPPED


def test_session_publishes_structured_microphone_telemetry() -> None:
    class Runtime:
        def load_pipeline(self, config):
            del config
            return object()

        def stream(self, config, pipeline, input_device, stop_event, telemetry, max_runtime_sec):
            del config, pipeline, input_device, stop_event, max_runtime_sec
            telemetry.audio_level(0.25)
            telemetry.audio_dropped(3)
            telemetry.warning("input overflow")
            return ()

    session = AsrSession(StreamConfig(model="unused", device="cpu"), runtime=Runtime())
    events = []
    session.subscribe(events.append)

    session.start()
    assert session.wait(timeout=1)

    assert [event.rms for event in events if isinstance(event, AudioLevelChanged)] == [0.25]
    assert [event.blocks for event in events if isinstance(event, AudioDropped)] == [3]
    assert [event.message for event in events if isinstance(event, SessionWarning)] == ["input overflow"]


def test_session_reports_backend_failures_without_raising_on_caller_thread() -> None:
    class Runtime:
        def load_pipeline(self, config):
            del config
            raise RuntimeError("model failed")

    session = AsrSession(StreamConfig(model="unused", device="cpu"), runtime=Runtime())
    events = []
    session.subscribe(events.append)

    session.start()
    assert session.wait(timeout=1)

    errors = [event for event in events if isinstance(event, SessionError)]
    assert errors == [SessionError(message="model failed", exception_type="RuntimeError")]
    assert session.state is SessionState.FAILED


def test_stop_during_model_loading_prevents_microphone_start() -> None:
    loading = threading.Event()
    release = threading.Event()

    class Runtime:
        stream_called = False

        def load_pipeline(self, config):
            del config
            loading.set()
            assert release.wait(timeout=1)
            return object()

        def stream(self, config, pipeline, input_device, stop_event, telemetry, max_runtime_sec):
            del config, pipeline, input_device, stop_event, telemetry, max_runtime_sec
            self.stream_called = True
            return ()

    runtime = Runtime()
    session = AsrSession(StreamConfig(model="unused", device="cpu"), runtime=runtime)

    session.start()
    assert loading.wait(timeout=1)
    session.stop()
    release.set()

    assert session.wait(timeout=1)
    assert runtime.stream_called is False
    assert session.state is SessionState.STOPPED


def test_stop_drains_all_final_transcript_updates() -> None:
    running = threading.Event()

    class Runtime:
        def load_pipeline(self, config):
            del config
            return object()

        def stream(self, config, pipeline, input_device, stop_event, telemetry, max_runtime_sec):
            del config, pipeline, input_device, telemetry, max_runtime_sec
            running.set()
            assert stop_event.wait(timeout=1)
            yield StreamUpdate(utterance_boundary=True)
            yield StreamUpdate(final=FinalTranscript(text="你好。", raw_text="你好"))

    session = AsrSession(StreamConfig(model="unused", device="cpu"), runtime=Runtime())
    events = []
    session.subscribe(events.append)

    session.start()
    assert running.wait(timeout=1)
    session.stop()
    assert session.wait(timeout=1)

    updates = [event.update for event in events if isinstance(event, TranscriptUpdated)]
    assert len(updates) == 2
    assert updates[-1].final == FinalTranscript(text="你好。", raw_text="你好")


def test_restart_reuses_loaded_model_pipeline() -> None:
    class Runtime:
        load_count = 0

        def load_pipeline(self, config):
            del config
            self.load_count += 1
            return object()

        def stream(self, config, pipeline, input_device, stop_event, telemetry, max_runtime_sec):
            del config, pipeline, input_device, stop_event, telemetry, max_runtime_sec
            return ()

    runtime = Runtime()
    session = AsrSession(StreamConfig(model="unused", device="cpu"), runtime=runtime)

    session.start()
    assert session.wait(timeout=1)
    session.start()
    assert session.wait(timeout=1)

    assert runtime.load_count == 1
