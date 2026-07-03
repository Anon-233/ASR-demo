from __future__ import annotations

import argparse
import os
import queue
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

DEFAULT_REMOTE_MODEL = "paraformer-zh-streaming"
DEFAULT_MODEL_DIR = Path("models/paraformer-zh-streaming")
DEFAULT_CHUNK_SIZE = [0, 10, 5]
DEFAULT_SAMPLE_RATE = 16_000
DEFAULT_PROXY = "socks5h://127.0.0.1:10808"
DEFAULT_DEVICE = "auto"


def normalize_proxy(value: str) -> str:
    if "://" in value:
        return value
    return f"socks5h://{value}"


def apply_proxy(proxy: str | None) -> None:
    if proxy is None:
        return

    normalized = normalize_proxy(proxy)
    for key in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
        os.environ[key] = normalized
        os.environ[key.lower()] = normalized


def chunk_stride_samples(chunk_size: list[int]) -> int:
    # FunASR's streaming example defines chunk_stride = chunk_size[1] * 960.
    return chunk_size[1] * 960


def append_delta(previous: str, current: str) -> tuple[str, str]:
    if not current:
        return "", previous
    if current == previous:
        return "", previous
    if current.startswith(previous):
        return current[len(previous) :], current
    return current, current


def iter_audio_chunks(audio: np.ndarray, chunk_size: int) -> Iterable[np.ndarray]:
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0")

    for start in range(0, len(audio), chunk_size):
        chunk = audio[start : start + chunk_size]
        if len(chunk) < chunk_size:
            chunk = np.pad(chunk, (0, chunk_size - len(chunk)))
        yield chunk.astype(np.float32, copy=False)


def parse_chunk_size(value: str) -> list[int]:
    parts = [int(part.strip()) for part in value.split(",")]
    if len(parts) != 3:
        raise argparse.ArgumentTypeError("chunk size must contain three comma-separated integers, e.g. 0,10,5")
    return parts


def parse_input_device(value: str | None) -> int | str | None:
    if value is None:
        return None
    try:
        return int(value)
    except ValueError:
        return value


def resolve_device(device: str) -> str:
    if device != "auto":
        return device

    import torch

    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda:0"
    return "cpu"


def ensure_model_path(model: str) -> str:
    model_path = Path(model)
    if model_path.exists():
        return str(model_path)

    if model == str(DEFAULT_MODEL_DIR):
        from modelscope import snapshot_download

        DEFAULT_MODEL_DIR.parent.mkdir(parents=True, exist_ok=True)
        return snapshot_download(DEFAULT_REMOTE_MODEL, local_dir=str(DEFAULT_MODEL_DIR))

    return model


@dataclass(frozen=True)
class StreamConfig:
    model: str
    device: str
    sample_rate: int
    chunk_size: list[int]
    encoder_chunk_look_back: int
    decoder_chunk_look_back: int


def create_model(config: StreamConfig):
    from funasr import AutoModel

    return AutoModel(
        model=ensure_model_path(config.model),
        device=config.device,
        disable_update=True,
        disable_pbar=True,
    )


def generate_text(model, chunk: np.ndarray, cache: dict, is_final: bool, config: StreamConfig) -> str:
    result = model.generate(
        input=chunk,
        cache=cache,
        is_final=is_final,
        chunk_size=config.chunk_size,
        encoder_chunk_look_back=config.encoder_chunk_look_back,
        decoder_chunk_look_back=config.decoder_chunk_look_back,
    )
    if not result:
        return ""
    return str(result[0].get("text", ""))


def transcribe_chunks(model, chunks: list[np.ndarray], config: StreamConfig) -> str:
    cache: dict = {}
    previous = ""
    full_text = ""

    for index, chunk in enumerate(chunks):
        text = generate_text(model, chunk, cache, index == len(chunks) - 1, config)
        delta, previous = append_delta(previous, text)
        if delta:
            full_text += delta.lstrip("\n")

    return full_text


def list_devices() -> None:
    import sounddevice as sd

    print(sd.query_devices())


def run_microphone(config: StreamConfig, input_device: int | str | None, max_runtime_sec: float | None) -> None:
    import sounddevice as sd

    model = create_model(config)
    cache: dict = {}
    stride = chunk_stride_samples(config.chunk_size)
    audio_queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=32)
    previous = ""
    started_at = time.time()

    def callback(indata, frames, time_info, status) -> None:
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

    print("Starting FunASR paraformer-zh-streaming. Press Ctrl+C to stop.")
    print(f"Model: {config.model} | Device: {config.device} | Chunk: {stride} samples")
    print()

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

                text = generate_text(model, chunk, cache, False, config)
                delta, previous = append_delta(previous, text)
                if delta:
                    print(delta, end="", flush=True)
        except KeyboardInterrupt:
            pass

    final_text = generate_text(model, np.zeros(stride, dtype=np.float32), cache, True, config)
    delta, _ = append_delta(previous, final_text)
    if delta:
        print(delta, end="", flush=True)
    print()


def run_file(config: StreamConfig, path: str) -> None:
    import soundfile as sf

    model = create_model(config)
    audio, sample_rate = sf.read(path, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sample_rate != config.sample_rate:
        raise ValueError(f"Expected {config.sample_rate} Hz audio, got {sample_rate} Hz. Please resample first.")

    chunks = list(iter_audio_chunks(audio, chunk_stride_samples(config.chunk_size)))
    print(transcribe_chunks(model, chunks, config))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Realtime Chinese ASR demo using FunASR paraformer-zh-streaming.")
    parser.add_argument("--model", default=str(DEFAULT_MODEL_DIR), help=f"FunASR model name or local path. Default: {DEFAULT_MODEL_DIR}")
    parser.add_argument("--device", default=DEFAULT_DEVICE, help='Inference device. Default: "auto" chooses mps, cuda:0, then cpu.')
    parser.add_argument("--sample-rate", type=int, default=DEFAULT_SAMPLE_RATE)
    parser.add_argument("--chunk-size", type=parse_chunk_size, default=DEFAULT_CHUNK_SIZE, help="FunASR chunk_size triple. Default: 0,10,5")
    parser.add_argument("--encoder-look-back", type=int, default=4)
    parser.add_argument("--decoder-look-back", type=int, default=1)
    parser.add_argument("--input-device", default=None, help="sounddevice input device id or name")
    parser.add_argument("--list-devices", action="store_true", help="List sounddevice audio devices and exit")
    parser.add_argument("--file", default=None, help="Optional 16 kHz mono WAV file to stream through the model instead of using the microphone")
    parser.add_argument("--max-runtime-sec", type=float, default=None, help="Stop microphone mode automatically after N seconds")
    parser.add_argument("--proxy", default=DEFAULT_PROXY, help=f"Proxy used for model downloads. Default: {DEFAULT_PROXY}")
    parser.add_argument("--no-proxy", action="store_true", help="Do not set proxy environment variables")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.list_devices:
        list_devices()
        return

    apply_proxy(None if args.no_proxy else args.proxy)
    config = StreamConfig(
        model=args.model,
        device=resolve_device(args.device),
        sample_rate=args.sample_rate,
        chunk_size=args.chunk_size,
        encoder_chunk_look_back=args.encoder_look_back,
        decoder_chunk_look_back=args.decoder_look_back,
    )

    if args.file:
        run_file(config, args.file)
    else:
        run_microphone(config, parse_input_device(args.input_device), args.max_runtime_sec)


if __name__ == "__main__":
    main()
