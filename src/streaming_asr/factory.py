from __future__ import annotations

from streaming_asr.interfaces import PunctuationRestorer, SpeakerIdentifier, StreamingRecognizer
from streaming_asr.model_repository import ModelRepository
from streaming_asr.pipeline import AsrPipeline, StreamConfig
from streaming_asr.wrappers import PunctuationWrapper, SpeakerWrapper, StreamingAsrWrapper


def build_pipeline(config: StreamConfig, repository: ModelRepository | None = None) -> AsrPipeline:
    repository = repository or ModelRepository()
    recognizer: StreamingRecognizer = StreamingAsrWrapper(
        model_path=repository.resolve(config.model),
        device=config.device,
        chunk_size=config.resolved_chunk_size,
        encoder_chunk_look_back=config.encoder_chunk_look_back,
        decoder_chunk_look_back=config.decoder_chunk_look_back,
    )
    punctuation: PunctuationRestorer | None = None
    if config.punctuate:
        punctuation = PunctuationWrapper(repository.resolve(config.punc_model), config.device)
    speaker: SpeakerIdentifier | None = None
    if config.speaker_labels:
        speaker = SpeakerWrapper(repository.resolve(config.speaker_model), config.device, config.speaker_threshold)
    return AsrPipeline(config, recognizer=recognizer, punctuation=punctuation, speaker=speaker)

