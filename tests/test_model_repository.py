from pathlib import Path
import sys
from types import SimpleNamespace

from streaming_asr.model_repository import DEFAULT_MODEL_ROOT, ModelRepository
from streaming_asr.utils import ensure_model_path


def test_remote_model_id_downloads_inside_repository_root(tmp_path) -> None:
    calls: list[tuple[str, str]] = []

    def download(model_id: str, local_dir: str) -> str:
        calls.append((model_id, local_dir))
        target = Path(local_dir)
        target.mkdir(parents=True)
        (target / "config.yaml").write_text("model: fake", encoding="utf-8")
        (target / "model.pt").write_bytes(b"weights")
        return str(target)

    repository = ModelRepository(model_root=tmp_path / "models", downloader=download)

    resolved = repository.resolve("iic/custom-model")

    assert resolved == str(tmp_path / "models" / "external" / "iic--custom-model")
    assert calls == [("iic/custom-model", resolved)]


def test_incomplete_default_model_directory_is_resumed(tmp_path) -> None:
    target = tmp_path / "models" / "paraformer-zh-streaming"
    target.mkdir(parents=True)
    (target / "config.yaml").write_text("model: incomplete", encoding="utf-8")
    calls: list[tuple[str, str]] = []

    def download(model_id: str, local_dir: str) -> str:
        calls.append((model_id, local_dir))
        (Path(local_dir) / "model.pt").write_bytes(b"weights")
        return local_dir

    repository = ModelRepository(model_root=tmp_path / "models", downloader=download)

    resolved = repository.resolve("models/paraformer-zh-streaming")

    assert resolved == str(target)
    assert calls == [("paraformer-zh-streaming", str(target))]


def test_default_model_path_is_anchored_to_project_when_cwd_changes(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setitem(
        sys.modules,
        "modelscope",
        SimpleNamespace(snapshot_download=lambda model_id, local_dir: local_dir),
    )

    resolved = ensure_model_path("models/paraformer-zh-streaming")

    assert resolved == str(DEFAULT_MODEL_ROOT / "paraformer-zh-streaming")
