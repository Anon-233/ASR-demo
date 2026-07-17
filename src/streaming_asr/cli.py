from __future__ import annotations

import argparse

from streaming_asr.constants import (
    DEFAULT_ASR_MODEL_DIR,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_DEVICE,
    DEFAULT_PROXY,
    DEFAULT_PUNC_MODEL_DIR,
    DEFAULT_SAMPLE_RATE,
    DEFAULT_SPEAKER_MODEL_DIR,
)
from streaming_asr.pipeline import StreamConfig, run_file_pipeline, stream_microphone
from streaming_asr.tui import BasicTuiDisplay, PlainDisplay
from streaming_asr.utils import apply_proxy, chunk_stride_samples, parse_chunk_size, parse_input_device, resolve_device


def list_devices() -> None:
    import sounddevice as sd

    print(sd.query_devices())


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Realtime ASR demo with streaming transcription and optional post-processing.")
    parser.add_argument("--model", default=str(DEFAULT_ASR_MODEL_DIR), help=f"FunASR model name or local path. Default: {DEFAULT_ASR_MODEL_DIR}")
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
    parser.add_argument("--punctuate", action="store_true", help="Restore punctuation for finalized utterances with ct-punc")
    parser.add_argument("--punc-model", default=str(DEFAULT_PUNC_MODEL_DIR), help=f"Punctuation model path. Default: {DEFAULT_PUNC_MODEL_DIR}")
    parser.add_argument("--speaker-labels", action="store_true", help="Add speaker0/speaker1 labels to finalized utterances with CAM++ embeddings")
    parser.add_argument("--speaker-model", default=str(DEFAULT_SPEAKER_MODEL_DIR), help=f"Speaker model path. Default: {DEFAULT_SPEAKER_MODEL_DIR}")
    parser.add_argument("--speaker-threshold", type=float, default=0.45, help="Cosine similarity threshold for reusing an existing speaker label")
    parser.add_argument("--vad-rms", type=float, default=0.015, help="RMS threshold used by the simple utterance segmenter")
    parser.add_argument("--silence-sec", type=float, default=0.8, help="Finalize an utterance after this much silence")
    parser.add_argument("--max-utterance-sec", type=float, default=12.0, help="Finalize an utterance after this duration even without silence")
    parser.add_argument("--audio-block-ms", type=int, default=100, help="Microphone/VAD block duration in milliseconds. Default: 100")
    parser.add_argument("--tui", action="store_true", help="Use the basic terminal UI with a live partial line and finalized utterance list")
    return parser


def config_from_args(args: argparse.Namespace) -> StreamConfig:
    return StreamConfig(
        model=args.model,
        device=resolve_device(args.device),
        sample_rate=args.sample_rate,
        chunk_size=args.chunk_size,
        encoder_chunk_look_back=args.encoder_look_back,
        decoder_chunk_look_back=args.decoder_look_back,
        punctuate=args.punctuate,
        punc_model=args.punc_model,
        speaker_labels=args.speaker_labels,
        speaker_model=args.speaker_model,
        speaker_threshold=args.speaker_threshold,
        vad_rms=args.vad_rms,
        silence_sec=args.silence_sec,
        max_utterance_sec=args.max_utterance_sec,
        audio_block_ms=args.audio_block_ms,
    )


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.list_devices:
        list_devices()
        return

    apply_proxy(None if args.no_proxy else args.proxy)
    config = config_from_args(args)

    if args.file:
        for transcript in run_file_pipeline(config, args.file):
            print(transcript.format())
        return

    display = BasicTuiDisplay() if args.tui else PlainDisplay(show_partials=not (config.punctuate or config.speaker_labels))
    stride = chunk_stride_samples(config.resolved_chunk_size)
    display.on_start(config, stride)

    current_text = ""
    for update in stream_microphone(config, parse_input_device(args.input_device), args.max_runtime_sec):
        if update.delta:
            current_text += update.delta
            display.on_partial(update.delta, current_text)
        if update.utterance_boundary:
            current_text = ""
            display.on_boundary()
        if update.final:
            display.on_final(update.final)

    display.on_stop()


if __name__ == "__main__":
    main()
