from __future__ import annotations

import os
import sys
from types import SimpleNamespace

import numpy as np

from streaming_asr.pipeline import AsrPipeline, FinalTranscript, StreamConfig, UtteranceSegmenter, transcribe_chunks
from streaming_asr.tui import PlainDisplay
from streaming_asr.wrappers.speaker import SpeakerWrapper, cosine_similarity
from streaming_asr_demo import (
    DEFAULT_CHUNK_SIZE,
    DEFAULT_MODEL_DIR,
    DEFAULT_REMOTE_MODEL,
    append_delta,
    apply_proxy,
    chunk_stride_samples,
    ensure_model_path,
    generate_text,
    iter_audio_chunks,
    normalize_proxy,
    resolve_device,
)


def test_default_model_is_streaming_asring() -> None:
    assert DEFAULT_REMOTE_MODEL == "paraformer-zh-streaming"
    assert str(DEFAULT_MODEL_DIR) == "models/paraformer-zh-streaming"


def test_ensure_model_path_returns_existing_local_path(tmp_path) -> None:
    model_dir = tmp_path / "model"
    model_dir.mkdir()

    assert ensure_model_path(str(model_dir)) == str(model_dir)


def test_resolve_device_keeps_explicit_device() -> None:
    assert resolve_device("mps") == "mps"
    assert resolve_device("cpu") == "cpu"


def test_resolve_device_auto_prefers_mps(monkeypatch) -> None:
    fake_torch = SimpleNamespace(
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: True)),
        cuda=SimpleNamespace(is_available=lambda: True),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    assert resolve_device("auto") == "mps"


def test_resolve_device_auto_falls_back_to_cuda(monkeypatch) -> None:
    fake_torch = SimpleNamespace(
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: False)),
        cuda=SimpleNamespace(is_available=lambda: True),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    assert resolve_device("auto") == "cuda:0"


def test_default_chunk_stride_is_600ms_at_16khz() -> None:
    assert DEFAULT_CHUNK_SIZE == [0, 10, 5]
    assert chunk_stride_samples(DEFAULT_CHUNK_SIZE) == 9_600


def test_normalize_proxy_defaults_to_socks5h() -> None:
    assert normalize_proxy("127.0.0.1:10808") == "socks5h://127.0.0.1:10808"


def test_apply_proxy_sets_uppercase_and_lowercase(monkeypatch) -> None:
    for key in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        monkeypatch.delenv(key, raising=False)

    apply_proxy("127.0.0.1:10808")

    assert os.environ["HTTPS_PROXY"] == "socks5h://127.0.0.1:10808"
    assert os.environ["https_proxy"] == "socks5h://127.0.0.1:10808"


def test_append_delta_outputs_only_new_suffix() -> None:
    assert append_delta("你好", "你好世界") == ("世界", "你好世界")
    assert append_delta("你好世界", "你好世界") == ("", "你好世界")
    assert append_delta("旧文本", "新文本") == ("新文本", "新文本")


def test_append_delta_treats_non_prefix_streaming_text_as_next_fragment() -> None:
    first_delta, previous = append_delta("", "你")
    second_delta, previous = append_delta(previous, "好")

    assert first_delta + second_delta == "你好"
    assert "\n" not in first_delta + second_delta


def test_iter_audio_chunks_pads_final_chunk() -> None:
    audio = np.arange(10, dtype=np.float32)
    chunks = list(iter_audio_chunks(audio, chunk_size=4))

    assert len(chunks) == 3
    assert chunks[-1].shape == (4,)
    assert chunks[-1].tolist() == [8.0, 9.0, 0.0, 0.0]


def test_cosine_similarity_handles_normalized_vectors() -> None:
    assert cosine_similarity(np.array([1.0, 0.0]), np.array([1.0, 0.0])) == 1.0
    assert cosine_similarity(np.array([1.0, 0.0]), np.array([0.0, 1.0])) == 0.0


def test_utterance_segmenter_finalizes_after_silence() -> None:
    segmenter = UtteranceSegmenter(sample_rate=10, vad_rms=0.5, silence_sec=0.2, max_utterance_sec=10)

    assert segmenter.accept(np.ones(3, dtype=np.float32), "你好") is None
    segment = segmenter.accept(np.zeros(2, dtype=np.float32), "")

    assert segment is not None
    assert segment.text == "你好"
    assert segment.audio.shape == (5,)


def test_pipeline_flushes_asr_before_finalizing_utterance_boundary() -> None:
    class DelayedFinalAsr:
        def __init__(self) -> None:
            self.calls: list[bool] = []
            self.reset_called = False

        def transcribe_chunk(self, chunk, is_final: bool = False) -> str:
            del chunk
            self.calls.append(is_final)
            if is_final:
                return "下一行"
            return "下一" if len(self.calls) == 1 else ""

        def reset(self) -> None:
            self.reset_called = True

    asr = DelayedFinalAsr()
    config = StreamConfig(
        model="unused",
        device="cpu",
        sample_rate=10,
        vad_rms=0.5,
        silence_sec=0.2,
        max_utterance_sec=10,
    )
    pipeline = AsrPipeline(config, recognizer=asr)

    _, first_final = pipeline.process_chunk(np.ones(3, dtype=np.float32))
    second_delta, second_final = pipeline.process_chunk(np.zeros(2, dtype=np.float32))

    assert first_final is None
    assert second_final is not None
    assert second_delta == "行"
    assert second_final.raw_text == "下一行"
    assert asr.calls == [False, False, True]
    assert asr.reset_called is True


def test_plain_display_with_postprocessing_prints_only_final(capsys) -> None:
    display = PlainDisplay(show_partials=False)

    display.on_partial("你好", "你好")
    display.on_final(FinalTranscript(text="你好。", raw_text="你好", speaker="speaker0"))

    assert capsys.readouterr().out == "[speaker0] 你好。\n"


def test_transcribe_chunks_uses_supplied_model() -> None:
    class SuppliedAsr:
        def __init__(self) -> None:
            self.calls = 0

        def transcribe_chunk(self, chunk, is_final: bool = False) -> str:
            del chunk, is_final
            self.calls += 1
            return "你好"

    model = SuppliedAsr()
    config = StreamConfig(model="must-not-load", device="cpu")

    assert transcribe_chunks(model, [np.ones(4, dtype=np.float32)], config) == "你好"
    assert model.calls == 1


def test_compat_generate_text_uses_supplied_cache() -> None:
    class UnderlyingModel:
        def __init__(self) -> None:
            self.cache = None

        def generate(self, **kwargs):
            self.cache = kwargs["cache"]
            return [{"text": "你好"}]

    class WrappedModel:
        def __init__(self) -> None:
            self.model = UnderlyingModel()

    model = WrappedModel()
    cache: dict = {}
    config = StreamConfig(model="unused", device="cpu")

    assert generate_text(model, np.ones(4, dtype=np.float32), cache, True, config) == "你好"
    assert model.model.cache is cache


def test_speaker_wrapper_returns_unknown_when_embedding_is_missing() -> None:
    class MissingEmbeddingModel:
        def generate(self, input):
            del input
            return [{}]

    speaker = SpeakerWrapper(model=MissingEmbeddingModel())

    assert speaker.identify(np.ones(1600, dtype=np.float32)) == "unknown"
