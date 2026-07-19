# Streaming ASR Demo

Minimal terminal realtime ASR demo with streaming transcription, optional punctuation, optional speaker labels, and a basic terminal UI.

## Setup

```bash
uv sync
```

This project currently targets Python 3.14. The dependency set requires `numba>=0.61` so `llvmlite` resolves to a Python 3.14-compatible build.

Model paths are local to this project:

```text
models/paraformer-zh-streaming
models/ct-punc
models/cam++
```

If a model directory is missing or incomplete, the script downloads or resumes it under the project-local `models/` directory. Arbitrary ModelScope IDs are stored under `models/external/`; set `ASR_MODEL_ROOT` only when you intentionally want a different model root. A directory is considered complete when it contains `config.yaml` and at least one supported weight file.

The ASR model's 220M parameter count does not mean a 220MB checkpoint: the downloaded float32 `model.pt` is about 881MB, which is expected for roughly 220M parameters.

The current default wrappers use FunASR `paraformer-zh-streaming` for ASR, `ct-punc` for punctuation, and `cam++` embeddings for speaker labels. The wrapper classes are isolated under `src/streaming_asr/wrappers/` so these models can be replaced later without rewriting the CLI or pipeline.

## Microphone Streaming

List input devices:

```bash
uv run asr-stream --list-devices
```

Start realtime microphone transcription:

```bash
uv run asr-stream
```

The default `--device auto` selects `mps` on Apple Silicon when PyTorch reports MPS as available, then `cuda:0`, then `cpu`. You can force a device explicitly:

```bash
uv run asr-stream --device mps
uv run asr-stream --device cpu
```

Use a specific input device:

```bash
uv run asr-stream --input-device 1
```

Stop automatically after 10 seconds:

```bash
uv run asr-stream --max-runtime-sec 10
```

Enable finalized punctuation and speaker labels:

```bash
uv run asr-stream --punctuate --speaker-labels
```

Use the basic terminal UI:

```bash
uv run asr-stream --tui --punctuate --speaker-labels
```

## File Streaming

The file path must be 16 kHz mono WAV. The demo feeds it chunk by chunk through the same streaming API:

```bash
uv run asr-stream --file speech.wav
```

Run the bundled sample through ASR, punctuation, and speaker labeling:

```bash
uv run asr-stream --file models/paraformer-zh-streaming/example/asr_example.wav --punctuate --speaker-labels
```

## Streaming Parameters

The default FunASR streaming settings follow the official example:

```text
chunk_size = [0, 10, 5]
chunk_stride = chunk_size[1] * 960 = 9600 samples
```

At 16 kHz, 9600 samples is 600 ms. You can adjust it with:

```bash
uv run asr-stream --chunk-size 0,10,5 --encoder-look-back 4 --decoder-look-back 1
```

Microphone capture and VAD use smaller 100 ms blocks while the recognizer still receives its required 600 ms chunks. This lets the default 0.8 second silence threshold finalize near 0.8 seconds instead of rounding it to the next ASR chunk. The capture resolution can be adjusted independently:

```bash
uv run asr-stream --audio-block-ms 100 --silence-sec 0.8
```

Punctuation and speaker identification run on a single background worker in utterance order, so those models do not block consumption of microphone audio. If inference still falls behind far enough to overflow the bounded audio queue, the CLI reports the number of dropped input blocks instead of failing silently.

## Architecture

The code is split by responsibility:

```text
src/streaming_asr/cli.py              CLI argument parsing and command dispatch
src/streaming_asr/events.py           GUI-safe backend event value objects
src/streaming_asr/interfaces.py       model adapter protocols used by the pipeline
src/streaming_asr/factory.py          concrete wrapper construction and dependency injection
src/streaming_asr/microphone.py       cancellable audio capture and structured telemetry
src/streaming_asr/model_repository.py project-local model resolution and download validation
src/streaming_asr/pipeline.py         streaming ASR, utterance segmentation, post-processing orchestration
src/streaming_asr/postprocessing.py   ordered asynchronous final transcript processing
src/streaming_asr/session.py          model lifecycle, state machine, and event subscriptions
src/streaming_asr/tui.py              plain output and basic terminal UI display
src/streaming_asr/wrappers/asr.py     streaming ASR model wrapper
src/streaming_asr/wrappers/punctuation.py
src/streaming_asr/wrappers/speaker.py
```

`AsrPipeline` depends only on the protocols in `interfaces.py`; replacing a model implementation is isolated to a wrapper and the composition in `factory.py`.

`AsrSession` is the application-facing backend interface used by the CLI and future GUI adapters. It loads models off the caller thread, caches the loaded pipeline across recording restarts, supports cooperative cancellation, and publishes typed events for state, transcripts, audio levels, dropped input, warnings, and errors:

```python
from streaming_asr import AsrSession, StreamConfig, TranscriptUpdated

session = AsrSession(StreamConfig(model="models/paraformer-zh-streaming", device="mps"))

def handle(event):
    if isinstance(event, TranscriptUpdated) and event.update.final:
        print(event.update.final.format())

unsubscribe = session.subscribe(handle)
session.start()

# Called later by the UI's stop action:
def stop_recording():
    session.stop()

# Called during application shutdown:
session.stop()
session.wait(timeout=5)
unsubscribe()
```

Event listeners are synchronous and may be invoked by either the caller or the backend worker thread. GUI adapters must always marshal events through their framework's queued signal or dispatcher before updating widgets.

`src/paraformer_stream_demo.py` and `src/streaming_asr_demo.py` are compatibility shims; new code should import from `streaming_asr`.
