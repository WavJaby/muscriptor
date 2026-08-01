"""Tests for the friendly authentication errors in utils/download.py."""

import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import muscriptor.utils.download as dl
import pytest
from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError


@pytest.mark.parametrize("exc", [GatedRepoError, RepositoryNotFoundError])
def test_gated_repo_maps_to_model_download_error(monkeypatch, exc):
    response = httpx.Response(
        status_code=401,
        request=httpx.Request("GET", "https://huggingface.co/api/models/x"),
    )

    def fake_download(repo_id, filename, **kwargs):
        raise exc("401 Client Error", response=response)

    monkeypatch.setattr(dl, "hf_hub_download", fake_download)
    with pytest.raises(dl.ModelDownloadError) as e:
        dl.download_if_necessary("hf://MuScriptor/muscriptor-medium/model.safetensors")
    msg = str(e.value)
    assert "hf auth login" in msg
    assert "HF_TOKEN" in msg
    assert "https://huggingface.co/MuScriptor/muscriptor-medium" in msg


def test_http_download_is_shared_across_threads(monkeypatch, tmp_path):
    monkeypatch.setattr(dl, "_CACHE_DIR", tmp_path)
    calls = 0
    calls_lock = threading.Lock()

    def fake_retrieve(url, destination, reporthook):
        nonlocal calls
        with calls_lock:
            calls += 1
        time.sleep(0.05)
        Path(destination).write_bytes(b"weights")

    monkeypatch.setattr(dl.urllib.request, "urlretrieve", fake_retrieve)
    url = "https://example.test/model.safetensors"
    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(dl.download_if_necessary, [url, url]))

    assert calls == 1
    assert results[0] == results[1]
    assert results[0].read_bytes() == b"weights"
    assert not list(tmp_path.glob("*.part*"))


def test_download_progress_uses_logger_without_console(caplog, capsys):
    caplog.set_level(logging.INFO, logger="huggingface_hub.muscriptor")
    progress = dl._LoggingTqdm(total=2)
    progress.update(1)
    progress.close()

    assert "download progress:" in caplog.text
    assert capsys.readouterr() == ("", "")
