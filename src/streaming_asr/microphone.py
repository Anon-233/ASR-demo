from __future__ import annotations

import queue
import sys
import threading
import time
from collections.abc import Callable, Iterable
from contextlib import AbstractContextManager
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from streaming_asr.pipeline import AsrPipeline, AudioActivityTracker, FinalTranscript, StreamConfig, StreamUpdate, UtteranceSegment
from streaming_asr.postprocessing import AsyncFinalizer
from streaming_asr.utils import chunk_stride_samples, rms


class MicrophoneTelemetry(Protocol):
    def audio_level(self, value: float) -> None: ...

    def audio_dropped(self, blocks: int) -> None: ...

    def warning(self, message: str) -> None: ...


class NullMicrophoneTelemetry:
    def audio_level(self, value: float) -> None:
        del value

    def audio_dropped(self, blocks: int) -> None:
        del blocks

    def warning(self, message: str) -> None:
        del message


class StderrMicrophoneTelemetry(NullMicrophoneTelemetry):
    def audio_dropped(self, blocks: int) -> None:
        print(f"\n[audio] dropped {blocks} input block(s); transcription may be incomplete", file=sys.stderr)

    def warning(self, message: str) -> None:
        print(f"\n[audio] {message}", file=sys.stderr)


InputStreamFactory = Callable[..., AbstractContextManager[Any]]


@dataclass(frozen=True)
class AudioInputDevice:
    index: int
    name: str
    input_channels: int
    default_sample_rate: float
    is_default: bool


def list_input_devices() -> list[AudioInputDevice]:
    import sounddevice as sd

    default_device = sd.default.device
    try:
        default_input = int(default_device[0])
    except (IndexError, TypeError):
        default_input = int(default_device)
    inputs: list[AudioInputDevice] = []
    for index, device in enumerate(sd.query_devices()):
        input_channels = int(device["max_input_channels"])
        if input_channels <= 0:
            continue
        inputs.append(
            AudioInputDevice(
                index=index,
                name=str(device["name"]),
                input_channels=input_channels,
                default_sample_rate=float(device["default_samplerate"]),
                is_default=index == default_input,
            )
        )
    return inputs


def iter_microphone_updates(
    config: StreamConfig,
    pipeline: AsrPipeline,
    input_device: int | str | None,
    stop_event: threading.Event,
    telemetry: MicrophoneTelemetry | None = None,
    *,
    max_runtime_sec: float | None = None,
    input_stream_factory: InputStreamFactory | None = None,
) -> Iterable[StreamUpdate]:
    telemetry = telemetry or NullMicrophoneTelemetry()
    if stop_event.is_set():
        return
    if input_stream_factory is None:
        import sounddevice as sd

        input_stream_factory = sd.InputStream

    stride = chunk_stride_samples(config.resolved_chunk_size)
    block_samples = min(stride, max(1, round(config.sample_rate * config.audio_block_ms / 1000)))
    audio_queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=128)
    warning_queue: queue.SimpleQueue[str] = queue.SimpleQueue()
    started_at = time.monotonic()
    dropped_chunks = 0
    dropped_lock = threading.Lock()
    finalizer = AsyncFinalizer(pipeline.finalize_segment) if pipeline.punctuation or pipeline.speaker else None
    activity = AudioActivityTracker(
        sample_rate=config.sample_rate,
        vad_rms=config.vad_rms,
        silence_sec=config.silence_sec,
        max_utterance_sec=config.max_utterance_sec,
    )
    pending_audio = np.array([], dtype=np.float32)

    def callback(indata, frames, time_info, status) -> None:
        nonlocal dropped_chunks
        del frames, time_info
        if status:
            warning_queue.put(str(status))
        audio = np.asarray(indata[:, 0], dtype=np.float32).copy()
        try:
            audio_queue.put_nowait(audio)
        except queue.Full:
            dropped = False
            try:
                audio_queue.get_nowait()
                dropped = True
            except queue.Empty:
                pass
            try:
                audio_queue.put_nowait(audio)
            except queue.Full:
                dropped = True
            if dropped:
                with dropped_lock:
                    dropped_chunks += 1

    def report_telemetry() -> None:
        nonlocal dropped_chunks
        with dropped_lock:
            count = dropped_chunks
            dropped_chunks = 0
        if count:
            telemetry.audio_dropped(count)
        while True:
            try:
                telemetry.warning(warning_queue.get_nowait())
            except queue.Empty:
                break

    def submit_segment(segment: UtteranceSegment | None) -> FinalTranscript | None:
        if segment is None:
            return None
        if finalizer is not None:
            finalizer.submit(segment)
            return None
        return pipeline.finalize_segment(segment)

    def process_audio(audio: np.ndarray, is_final: bool, boundary: bool) -> list[StreamUpdate]:
        if len(audio) > stride:
            raise ValueError(f"Audio block exceeds ASR stride: {len(audio)} > {stride}")
        asr_audio = np.pad(audio, (0, stride - len(audio))) if len(audio) < stride else audio
        delta, segment = pipeline.recognize_chunk(asr_audio, is_final=is_final, segment_audio=audio)
        if delta and not activity.active:
            activity.activate()
        update_boundary = boundary or segment is not None
        updates = [StreamUpdate(delta=delta, final=submit_segment(segment), utterance_boundary=update_boundary)]
        if finalizer is not None:
            updates.extend(StreamUpdate(final=ready) for ready in finalizer.drain_ready())
        return updates

    try:
        with input_stream_factory(
            samplerate=config.sample_rate,
            channels=1,
            dtype="float32",
            blocksize=block_samples,
            device=input_device,
            callback=callback,
        ):
            while not stop_event.is_set():
                if max_runtime_sec is not None and time.monotonic() - started_at >= max_runtime_sec:
                    break

                try:
                    chunk = audio_queue.get(timeout=0.2)
                except queue.Empty:
                    report_telemetry()
                    if finalizer is not None:
                        for ready in finalizer.drain_ready():
                            yield StreamUpdate(final=ready)
                    continue

                telemetry.audio_level(rms(chunk))
                report_telemetry()
                pending_audio = np.concatenate((pending_audio, chunk))
                boundary = activity.observe(chunk)
                if boundary:
                    while len(pending_audio) > stride:
                        yield from process_audio(pending_audio[:stride], is_final=False, boundary=False)
                        pending_audio = pending_audio[stride:]
                    yield from process_audio(pending_audio, is_final=True, boundary=True)
                    pending_audio = np.array([], dtype=np.float32)
                    activity.reset()
                elif len(pending_audio) >= stride:
                    asr_audio = pending_audio[:stride]
                    pending_audio = pending_audio[stride:]
                    for update in process_audio(asr_audio, is_final=False, boundary=False):
                        yield update
                        if update.utterance_boundary:
                            activity.reset()

        report_telemetry()
        yield from process_audio(pending_audio, is_final=True, boundary=activity.active)
        if finalizer is not None:
            for ready in finalizer.close():
                yield StreamUpdate(final=ready)
    finally:
        if finalizer is not None:
            finalizer.close()
