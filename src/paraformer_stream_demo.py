from __future__ import annotations

from streaming_asr.cli import build_parser, list_devices, main
from streaming_asr.constants import (
    DEFAULT_ASR_MODEL_DIR as DEFAULT_MODEL_DIR,
    DEFAULT_ASR_REMOTE_MODEL as DEFAULT_REMOTE_MODEL,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_DEVICE,
    DEFAULT_PROXY,
    DEFAULT_SAMPLE_RATE,
)
from streaming_asr.pipeline import AsrPipeline, StreamConfig, run_file_pipeline, stream_microphone, transcribe_chunks
from streaming_asr.tui import PlainDisplay
from streaming_asr.utils import (
    append_delta,
    apply_proxy,
    chunk_stride_samples,
    ensure_model_path,
    iter_audio_chunks,
    normalize_proxy,
    parse_chunk_size,
    parse_input_device,
    resolve_device,
)
from streaming_asr.wrappers import StreamingAsrWrapper


def create_model(config: StreamConfig) -> StreamingAsrWrapper:
    return StreamingAsrWrapper(
        model_path=config.model,
        device=config.device,
        chunk_size=config.resolved_chunk_size,
        encoder_chunk_look_back=config.encoder_chunk_look_back,
        decoder_chunk_look_back=config.decoder_chunk_look_back,
    )


def generate_text(model: StreamingAsrWrapper, chunk, cache: dict, is_final: bool, config: StreamConfig) -> str:
    underlying = getattr(model, "model", model)
    result = underlying.generate(
        input=chunk,
        cache=cache,
        is_final=is_final,
        chunk_size=config.resolved_chunk_size,
        encoder_chunk_look_back=config.encoder_chunk_look_back,
        decoder_chunk_look_back=config.decoder_chunk_look_back,
    )
    if not result:
        return ""
    return str(result[0].get("text", ""))


def run_file(config: StreamConfig, path: str) -> None:
    for transcript in run_file_pipeline(config, path):
        print(transcript.format())


def run_microphone(config: StreamConfig, input_device: int | str | None, max_runtime_sec: float | None) -> None:
    display = PlainDisplay(show_partials=not (config.punctuate or config.speaker_labels))
    current_text = ""
    for update in stream_microphone(config, input_device, max_runtime_sec):
        if update.delta:
            current_text += update.delta
            display.on_partial(update.delta, current_text)
        if update.utterance_boundary:
            current_text = ""
            display.on_boundary()
        if update.final:
            display.on_final(update.final)
    display.on_stop()


__all__ = [
    "AsrPipeline",
    "DEFAULT_CHUNK_SIZE",
    "DEFAULT_DEVICE",
    "DEFAULT_MODEL_DIR",
    "DEFAULT_PROXY",
    "DEFAULT_REMOTE_MODEL",
    "DEFAULT_SAMPLE_RATE",
    "StreamConfig",
    "append_delta",
    "apply_proxy",
    "build_parser",
    "chunk_stride_samples",
    "create_model",
    "ensure_model_path",
    "generate_text",
    "iter_audio_chunks",
    "list_devices",
    "main",
    "normalize_proxy",
    "parse_chunk_size",
    "parse_input_device",
    "resolve_device",
    "run_file",
    "run_microphone",
    "transcribe_chunks",
]
