from __future__ import annotations

import logging
import threading
from collections.abc import Callable, Iterable
from typing import Protocol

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
from streaming_asr.microphone import MicrophoneTelemetry, iter_microphone_updates
from streaming_asr.pipeline import AsrPipeline, StreamConfig, StreamUpdate

EventListener = Callable[[BackendEvent], None]
Unsubscribe = Callable[[], None]


class SessionRuntime(Protocol):
    def load_pipeline(self, config: StreamConfig) -> AsrPipeline: ...

    def stream(
        self,
        config: StreamConfig,
        pipeline: AsrPipeline,
        input_device: int | str | None,
        stop_event: threading.Event,
        telemetry: MicrophoneTelemetry,
        max_runtime_sec: float | None,
    ) -> Iterable[StreamUpdate]: ...


class DefaultSessionRuntime:
    def load_pipeline(self, config: StreamConfig) -> AsrPipeline:
        from streaming_asr.factory import build_pipeline

        return build_pipeline(config)

    def stream(
        self,
        config: StreamConfig,
        pipeline: AsrPipeline,
        input_device: int | str | None,
        stop_event: threading.Event,
        telemetry: MicrophoneTelemetry,
        max_runtime_sec: float | None,
    ) -> Iterable[StreamUpdate]:
        pipeline.reset_stream()
        return iter_microphone_updates(
            config,
            pipeline,
            input_device,
            stop_event,
            telemetry,
            max_runtime_sec=max_runtime_sec,
        )


class AsrSession:
    """Own a single cancellable realtime ASR run and publish backend events."""

    def __init__(
        self,
        config: StreamConfig,
        input_device: int | str | None = None,
        max_runtime_sec: float | None = None,
        *,
        runtime: SessionRuntime | None = None,
    ) -> None:
        self.config = config
        self.input_device = input_device
        self.max_runtime_sec = max_runtime_sec
        self._runtime = runtime or DefaultSessionRuntime()
        self._state = SessionState.STOPPED
        self._state_lock = threading.Lock()
        self._listeners: list[EventListener] = []
        self._listeners_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._pipeline: AsrPipeline | None = None
        self._lifecycle_lock = threading.Lock()

    @property
    def state(self) -> SessionState:
        with self._state_lock:
            return self._state

    def subscribe(self, listener: EventListener) -> Unsubscribe:
        with self._listeners_lock:
            self._listeners.append(listener)

        def unsubscribe() -> None:
            with self._listeners_lock:
                if listener in self._listeners:
                    self._listeners.remove(listener)

        return unsubscribe

    def start(self) -> None:
        with self._lifecycle_lock:
            if self._thread is not None and self._thread.is_alive():
                raise RuntimeError("ASR session is already running")
            self._stop_event.clear()
            self._set_state(SessionState.STARTING)
            thread = threading.Thread(target=self._run, name="asr-session", daemon=False)
            self._thread = thread
            thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self.state in {SessionState.STARTING, SessionState.LOADING, SessionState.RUNNING}:
            self._set_state(SessionState.STOPPING)

    def wait(self, timeout: float | None = None) -> bool:
        thread = self._thread
        if thread is None:
            return True
        if thread is threading.current_thread():
            raise RuntimeError("A session cannot wait for itself")
        thread.join(timeout)
        return not thread.is_alive()

    def audio_level(self, value: float) -> None:
        self._emit(AudioLevelChanged(rms=value))

    def audio_dropped(self, blocks: int) -> None:
        self._emit(AudioDropped(blocks=blocks))

    def warning(self, message: str) -> None:
        self._emit(SessionWarning(message=message))

    def _run(self) -> None:
        try:
            pipeline = self._pipeline
            if pipeline is None:
                if not self._set_active_state(SessionState.LOADING):
                    return
                pipeline = self._runtime.load_pipeline(self.config)
                self._pipeline = pipeline
            if self._stop_event.is_set():
                return

            if not self._set_active_state(SessionState.RUNNING):
                return
            for update in self._runtime.stream(
                self.config,
                pipeline,
                self.input_device,
                self._stop_event,
                self,
                self.max_runtime_sec,
            ):
                self._emit(TranscriptUpdated(update=update))
        except Exception as exc:
            self._emit(SessionError(message=str(exc), exception_type=type(exc).__name__))
            self._set_state(SessionState.FAILED)
            return
        finally:
            if self.state is not SessionState.FAILED:
                if self.state is not SessionState.STOPPING:
                    self._set_state(SessionState.STOPPING)
                self._set_state(SessionState.STOPPED)

    def _set_state(self, current: SessionState) -> None:
        with self._state_lock:
            previous = self._state
            if previous is current:
                return
            self._state = current
        self._emit(StateChanged(previous=previous, current=current))

    def _set_active_state(self, current: SessionState) -> bool:
        with self._state_lock:
            if self._state is SessionState.STOPPING or self._stop_event.is_set():
                return False
            previous = self._state
            if previous is current:
                return True
            self._state = current
        self._emit(StateChanged(previous=previous, current=current))
        return True

    def _emit(self, event: BackendEvent) -> None:
        with self._listeners_lock:
            listeners = tuple(self._listeners)
        for listener in listeners:
            try:
                listener(event)
            except Exception:
                logging.exception("ASR session event listener failed")
