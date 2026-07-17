from __future__ import annotations

import sys

from streaming_asr.pipeline import FinalTranscript, StreamConfig


class PlainDisplay:
    def __init__(self, show_partials: bool = True) -> None:
        self.show_partials = show_partials

    def on_start(self, config: StreamConfig, stride: int) -> None:
        print("Starting FunASR paraformer-zh-streaming. Press Ctrl+C to stop.")
        print(f"Model: {config.model} | Device: {config.device} | ASR chunk: {stride} samples | Audio block: {config.audio_block_ms} ms")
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
        if self.show_partials and delta:
            print(delta, end="", flush=True)

    def on_final(self, transcript: FinalTranscript) -> None:
        if not self.show_partials:
            print(transcript.format(), flush=True)

    def on_boundary(self) -> None:
        if self.show_partials:
            print(flush=True)

    def on_stop(self) -> None:
        print()


class BasicTuiDisplay:
    def __init__(self) -> None:
        self.current_text = ""

    def on_start(self, config: StreamConfig, stride: int) -> None:
        print("ASR Stream TUI")
        print(
            f"device={config.device} asr_chunk={stride} samples audio_block={config.audio_block_ms} ms "
            f"punctuate={config.punctuate} speaker={config.speaker_labels}"
        )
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
        sys.stdout.write("\r\x1b[K")
        print(transcript.format(), flush=True)
        if self.current_text:
            preview = self.current_text[-100:]
            sys.stdout.write(f"\rpartial: {preview}\x1b[K")
            sys.stdout.flush()

    def on_boundary(self) -> None:
        self.current_text = ""
        sys.stdout.write("\r\x1b[K")
        sys.stdout.flush()

    def on_stop(self) -> None:
        sys.stdout.write("\r\x1b[K")
        sys.stdout.flush()
