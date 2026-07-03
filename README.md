# Paraformer Streaming ASR Demo

Minimal terminal realtime Chinese ASR demo using FunASR `paraformer-zh-streaming`.

## Setup

```bash
uv sync
```

This project currently targets Python 3.14. The dependency set requires `numba>=0.61` so `llvmlite` resolves to a Python 3.14-compatible build.

The default model path is local to this project:

```text
models/paraformer-zh-streaming
```

If that directory does not exist, the script downloads `paraformer-zh-streaming` into that project-local path. The 220M parameter count does not mean a 220MB checkpoint: the downloaded float32 `model.pt` is about 881MB, which is expected for roughly 220M parameters.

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

## File Streaming

The file path must be 16 kHz mono WAV. The demo feeds it chunk by chunk through the same streaming API:

```bash
uv run asr-stream --file speech.wav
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
