from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Protocol

import numpy as np

from streaming_asr.constants import DEFAULT_CHUNK_SIZE, DEFAULT_SAMPLE_RATE
from streaming_asr.utils import append_delta, chunk_stride_samples, iter_audio_chunks, rms
from streaming_asr.wrappers import PunctuationWrapper, SpeakerWrapper, StreamingAsrWrapper


@dataclass(frozen=True)
class StreamConfig:
    model: str
    device: str
    sample_rate: int = DEFAULT_SAMPLE_RATE
    chunk_size: list[int] | None = None
    encoder_chunk_look_back: int = 4
    decoder_chunk_look_back: int = 1
    punctuate: bool = False
    punc_model: str = "models/ct-punc"
    speaker_labels: bool = False
    speaker_model: str = "models/cam++"
    speaker_threshold: float = 0.45
    vad_rms: float = 0.015
    silence_sec: float = 0.8
    max_utterance_sec: float = 12.0

    @property
    def resolved_chunk_size(self) -> list[int]:
        return self.chunk_size or DEFAULT_CHUNK_SIZE


@dataclass(frozen=True)
class FinalTranscript:
    text: str
    raw_text: str
    speaker: str | None = None

    def format(self) -> str:
        if self.speaker:
            return f"[{self.speaker}] {self.text}"
        return self.text


class TranscriptSink(Protocol):
    def on_start(self, config: StreamConfig, stride: int) -> None: ...

    def on_partial(self, delta: str, current_text: str) -> None: ...

    def on_final(self, transcript: FinalTranscript) -> None: ...

    def on_stop(self) -> None: ...


@dataclass
class UtteranceSegment:
    text: str
    audio: np.ndarray


class UtteranceSegmenter:
    def __init__(self, sample_rate: int, vad_rms: float, silence_sec: float, max_utterance_sec: float) -> None:
        self.sample_rate = sample_rate
        self.vad_rms = vad_rms
        self.silence_samples_limit = int(silence_sec * sample_rate)
        self.max_samples = int(max_utterance_sec * sample_rate)
        self.reset()

    def reset(self) -> None:
        self.active = False
        self.text = ""
        self.audio_chunks: list[np.ndarray] = []
        self.silence_samples = 0
        self.total_samples = 0

    def accept(self, chunk: np.ndarray, delta: str) -> UtteranceSegment | None:
        chunk = np.asarray(chunk, dtype=np.float32).reshape(-1)
        speech_like = bool(delta.strip()) or rms(chunk) >= self.vad_rms

        if not self.active and speech_like:
            self.active = True

        if not self.active:
            return None

        self.audio_chunks.append(chunk.copy())
        self.total_samples += len(chunk)
        if delta:
            self.text += delta

        if speech_like:
            self.silence_samples = 0
        else:
            self.silence_samples += len(chunk)

        if self.text.strip() and self._should_finalize():
            return self.flush()
        return None

    def flush(self) -> UtteranceSegment | None:
        if not self.active:
            return None

        text = self.text.strip()
        audio = np.concatenate(self.audio_chunks) if self.audio_chunks else np.array([], dtype=np.float32)
        self.reset()
        if not text:
            return None
        return UtteranceSegment(text=text, audio=audio)

    def _should_finalize(self) -> bool:
        return self.silence_samples >= self.silence_samples_limit or self.total_samples >= self.max_samples


class AsrPipeline:
    def __init__(
        self,
        config: StreamConfig,
        asr: StreamingAsrWrapper | None = None,
        punctuation: PunctuationWrapper | None = None,
        speaker: SpeakerWrapper | None = None,
    ) -> None:
        self.config = config
        self.asr = asr or StreamingAsrWrapper(
            model_path=config.model,
            device=config.device,
            chunk_size=config.resolved_chunk_size,
            encoder_chunk_look_back=config.encoder_chunk_look_back,
            decoder_chunk_look_back=config.decoder_chunk_look_back,
        )
        self.punctuation = punctuation if punctuation is not None else (
            PunctuationWrapper(config.punc_model, config.device) if config.punctuate else None
        )
        self.speaker = speaker if speaker is not None else (
            SpeakerWrapper(config.speaker_model, config.device, config.speaker_threshold) if config.speaker_labels else None
        )
        self.previous_asr_text = ""
        self.segmenter = UtteranceSegmenter(
            sample_rate=config.sample_rate,
            vad_rms=config.vad_rms,
            silence_sec=config.silence_sec,
            max_utterance_sec=config.max_utterance_sec,
        )

    def process_chunk(self, chunk: np.ndarray, is_final: bool = False) -> tuple[str, FinalTranscript | None]:
        text = self.asr.transcribe_chunk(chunk, is_final=is_final)
        delta, self.previous_asr_text = append_delta(self.previous_asr_text, text)
        segment = self.segmenter.accept(chunk, delta)
        if segment and not is_final:
            segment, boundary_delta = self._flush_asr_boundary(chunk, segment)
            delta += boundary_delta
        if is_final:
            segment = self.segmenter.flush() or segment
        final = self._finalize_segment(segment) if segment else None
        return delta, final

    def flush(self, stride: int) -> FinalTranscript | None:
        final_chunk = np.zeros(stride, dtype=np.float32)
        _, final = self.process_chunk(final_chunk, is_final=True)
        return final

    def transcribe_file(self, audio: np.ndarray) -> list[FinalTranscript]:
        stride = chunk_stride_samples(self.config.resolved_chunk_size)
        finals: list[FinalTranscript] = []
        chunks = list(iter_audio_chunks(audio, stride))
        for index, chunk in enumerate(chunks):
            _, final = self.process_chunk(chunk, is_final=index == len(chunks) - 1)
            if final:
                finals.append(final)
        if not finals:
            segment = self.segmenter.flush()
            if segment:
                finals.append(self._finalize_segment(segment))
        return finals

    def _finalize_segment(self, segment: UtteranceSegment | None) -> FinalTranscript | None:
        if segment is None:
            return None

        raw_text = segment.text.strip()
        if not raw_text:
            return None

        text = self.punctuation.punctuate(raw_text) if self.punctuation else raw_text
        speaker = self.speaker.identify(segment.audio) if self.speaker else None
        return FinalTranscript(text=text, raw_text=raw_text, speaker=speaker)

    def _flush_asr_boundary(self, chunk: np.ndarray, segment: UtteranceSegment) -> tuple[UtteranceSegment, str]:
        final_text = self.asr.transcribe_chunk(np.zeros_like(chunk, dtype=np.float32), is_final=True)
        final_delta, _ = append_delta(self.previous_asr_text, final_text)
        self._reset_asr_stream()
        if not final_delta:
            return segment, ""
        return UtteranceSegment(text=f"{segment.text}{final_delta}", audio=segment.audio), final_delta

    def _reset_asr_stream(self) -> None:
        self.asr.reset()
        self.previous_asr_text = ""


def transcribe_chunks(model, chunks: list[np.ndarray], config: StreamConfig) -> str:
    previous = ""
    text = ""
    cache: dict = {}
    for index, chunk in enumerate(chunks):
        is_final = index == len(chunks) - 1
        if hasattr(model, "transcribe_chunk"):
            current = model.transcribe_chunk(chunk, is_final=is_final)
        else:
            result = model.generate(
                input=chunk,
                cache=cache,
                is_final=is_final,
                chunk_size=config.resolved_chunk_size,
                encoder_chunk_look_back=config.encoder_chunk_look_back,
                decoder_chunk_look_back=config.decoder_chunk_look_back,
            )
            current = str(result[0].get("text", "")) if result else ""
        delta, previous = append_delta(previous, current)
        text += delta
    return text


def run_file_pipeline(config: StreamConfig, path: str) -> list[FinalTranscript]:
    import soundfile as sf

    audio, sample_rate = sf.read(path, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sample_rate != config.sample_rate:
        raise ValueError(f"Expected {config.sample_rate} Hz audio, got {sample_rate} Hz. Please resample first.")

    return AsrPipeline(config).transcribe_file(audio)


def stream_microphone(config: StreamConfig, input_device: int | str | None, max_runtime_sec: float | None) -> Iterable[tuple[str, FinalTranscript | None]]:
    import queue
    import sys
    import time

    import sounddevice as sd

    pipeline = AsrPipeline(config)
    stride = chunk_stride_samples(config.resolved_chunk_size)
    audio_queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=32)
    started_at = time.time()

    def callback(indata, frames, time_info, status) -> None:
        del frames, time_info
        if status:
            print(f"\n[audio] {status}", file=sys.stderr)
        audio = np.asarray(indata[:, 0], dtype=np.float32).copy()
        try:
            audio_queue.put_nowait(audio)
        except queue.Full:
            try:
                audio_queue.get_nowait()
            except queue.Empty:
                pass
            audio_queue.put_nowait(audio)

    with sd.InputStream(
        samplerate=config.sample_rate,
        channels=1,
        dtype="float32",
        blocksize=stride,
        device=input_device,
        callback=callback,
    ):
        try:
            while True:
                if max_runtime_sec is not None and time.time() - started_at >= max_runtime_sec:
                    break

                try:
                    chunk = audio_queue.get(timeout=0.2)
                except queue.Empty:
                    continue

                yield pipeline.process_chunk(chunk, is_final=False)
        except KeyboardInterrupt:
            pass

    final = pipeline.flush(stride)
    if final:
        yield "", final
