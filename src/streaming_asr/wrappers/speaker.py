from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from streaming_asr.constants import DEFAULT_SPEAKER_MODEL_DIR
from streaming_asr.utils import ensure_model_path, suppress_model_startup_noise


@dataclass
class SpeakerProfile:
    label: str
    embedding: np.ndarray
    count: int = 1


@dataclass
class SpeakerWrapper:
    model_path: str = str(DEFAULT_SPEAKER_MODEL_DIR)
    device: str = "cpu"
    threshold: float = 0.45
    profiles: list[SpeakerProfile] = field(default_factory=list)

    def __post_init__(self) -> None:
        from funasr import AutoModel

        with suppress_model_startup_noise():
            self.model = AutoModel(
                model=ensure_model_path(self.model_path),
                device=self.device,
                disable_update=True,
                disable_pbar=True,
            )

    def identify(self, audio: np.ndarray) -> str:
        embedding = self._embedding(audio)
        if embedding is None:
            return self._fallback_label()

        if not self.profiles:
            label = "speaker0"
            self.profiles.append(SpeakerProfile(label=label, embedding=embedding))
            return label

        scores = [cosine_similarity(profile.embedding, embedding) for profile in self.profiles]
        best_index = int(np.argmax(scores))
        if scores[best_index] >= self.threshold:
            self._update_profile(self.profiles[best_index], embedding)
            return self.profiles[best_index].label

        label = f"speaker{len(self.profiles)}"
        self.profiles.append(SpeakerProfile(label=label, embedding=embedding))
        return label

    def _embedding(self, audio: np.ndarray) -> np.ndarray | None:
        data = np.asarray(audio, dtype=np.float32).reshape(-1)
        if data.size == 0:
            return None

        result = self.model.generate(input=data)
        if not result or "spk_embedding" not in result[0]:
            return None

        embedding = result[0]["spk_embedding"]
        if hasattr(embedding, "detach"):
            embedding = embedding.detach().cpu().numpy()
        embedding = np.asarray(embedding, dtype=np.float32).reshape(-1)
        norm = np.linalg.norm(embedding)
        if norm == 0:
            return None
        return embedding / norm

    def _fallback_label(self) -> str:
        if self.profiles:
            return self.profiles[-1].label
        return "speaker0"

    @staticmethod
    def _update_profile(profile: SpeakerProfile, embedding: np.ndarray) -> None:
        merged = (profile.embedding * profile.count + embedding) / (profile.count + 1)
        norm = np.linalg.norm(merged)
        profile.embedding = merged if norm == 0 else merged / norm
        profile.count += 1


def cosine_similarity(left: np.ndarray, right: np.ndarray) -> float:
    left_norm = np.linalg.norm(left)
    right_norm = np.linalg.norm(right)
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return float(np.dot(left, right) / (left_norm * right_norm))
