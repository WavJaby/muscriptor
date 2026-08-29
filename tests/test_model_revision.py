from __future__ import annotations

from muscriptor.model_loading import _model_revision


def test_model_revision_uses_huggingface_snapshot_commit(tmp_path) -> None:
    weights = tmp_path / "snapshots" / "commit-a" / "model.safetensors"
    weights.parent.mkdir(parents=True)
    weights.write_bytes(b"weights")

    assert _model_revision(weights) == "hf:commit-a"


def test_model_revision_tracks_local_file_metadata(tmp_path) -> None:
    weights = tmp_path / "model.safetensors"
    weights.write_bytes(b"weights")

    revision = _model_revision(weights)

    assert revision.startswith(f"local:{weights.resolve()}:")
    assert f":{weights.stat().st_size}:" in revision
