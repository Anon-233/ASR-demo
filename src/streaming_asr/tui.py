from __future__ import annotations

import sys

from streaming_asr.pipeline import FinalTranscript, StreamConfig


class PlainDisplay:
    def on_start(self, config: StreamConfig, stride: int) -> None:
        print("Starting FunASR paraformer-zh-streaming. Press Ctrl+C to stop.")
        print(f"Model: {config.model} | Device: {config.device} | Chunk: {stride} samples")
        if config.punctuate or config.speaker_labels:
            enabled = []
            if config.punctuate:
                enabled.append("punctuation")
            if config.speaker_labels:
                enabled.append("speaker labels")
            print(f"Postprocess: {', '.join(enabled)}")
        print()

    def on_partial(self, delta: str, current_text: str) -> None:
        del current_text
        if delta:
            print(delta, end="", flush=True)

    def on_final(self, transcript: FinalTranscript) -> None:
        if transcript.speaker:
            print()
            print(transcript.format(), flush=True)
        elif transcript.text != transcript.raw_text:
            print()
            print(transcript.text, flush=True)

    def on_stop(self) -> None:
        print()


class BasicTuiDisplay:
    def __init__(self) -> None:
        self.current_text = ""

    def on_start(self, config: StreamConfig, stride: int) -> None:
        print("ASR Stream TUI")
        print(f"device={config.device} chunk={stride} samples punctuate={config.punctuate} speaker={config.speaker_labels}")
        print("Press Ctrl+C to stop.")
        print()

    def on_partial(self, delta: str, current_text: str) -> None:
        if not delta:
            return
        self.current_text = current_text
        preview = current_text[-100:]
        sys.stdout.write(f"\rpartial: {preview}\x1b[K")
        sys.stdout.flush()

    def on_final(self, transcript: FinalTranscript) -> None:
        self.current_text = ""
        sys.stdout.write("\r\x1b[K")
        print(transcript.format(), flush=True)

    def on_stop(self) -> None:
        sys.stdout.write("\r\x1b[K")
        sys.stdout.flush()

