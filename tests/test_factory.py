from __future__ import annotations

from streaming_asr import factory
from streaming_asr.pipeline import StreamConfig


def test_factory_resolves_and_injects_enabled_model_adapters(monkeypatch) -> None:
    resolved: list[str] = []

    class Repository:
        def resolve(self, model_ref: str) -> str:
            resolved.append(model_ref)
            return f"/project/models/{model_ref}"

    class Recognizer:
        def __init__(self, **kwargs) -> None:
            self.options = kwargs

        def transcribe_chunk(self, chunk, is_final: bool = False) -> str:
            del chunk, is_final
            return ""

        def reset(self) -> None:
            pass

    class Punctuation:
        def __init__(self, model_path: str, device: str) -> None:
            self.model_path = model_path
            self.device = device

        def punctuate(self, text: str) -> str:
            return text

    class Speaker:
        def __init__(self, model_path: str, device: str, threshold: float) -> None:
            self.model_path = model_path
            self.device = device
            self.threshold = threshold

        def identify(self, audio) -> str:
            del audio
            return "speaker0"

    monkeypatch.setattr(factory, "StreamingAsrWrapper", Recognizer)
    monkeypatch.setattr(factory, "PunctuationWrapper", Punctuation)
    monkeypatch.setattr(factory, "SpeakerWrapper", Speaker)
    config = StreamConfig(
        model="asr-id",
        device="mps",
        punctuate=True,
        punc_model="punc-id",
        speaker_labels=True,
        speaker_model="speaker-id",
        speaker_threshold=0.4,
    )

    pipeline = factory.build_pipeline(config, repository=Repository())

    assert resolved == ["asr-id", "punc-id", "speaker-id"]
    assert pipeline.asr.options["model_path"] == "/project/models/asr-id"
    assert pipeline.punctuation.model_path == "/project/models/punc-id"
    assert pipeline.speaker.model_path == "/project/models/speaker-id"


def test_factory_skips_disabled_postprocessors(monkeypatch) -> None:
    class Repository:
        def resolve(self, model_ref: str) -> str:
            return model_ref

    class Recognizer:
        def __init__(self, **kwargs) -> None:
            del kwargs

        def transcribe_chunk(self, chunk, is_final: bool = False) -> str:
            del chunk, is_final
            return ""

        def reset(self) -> None:
            pass

    monkeypatch.setattr(factory, "StreamingAsrWrapper", Recognizer)
    config = StreamConfig(model="asr-id", device="cpu")

    pipeline = factory.build_pipeline(config, repository=Repository())

    assert pipeline.punctuation is None
    assert pipeline.speaker is None
