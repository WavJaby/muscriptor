"""Weight download utility with caching in ~/.cache/muscriptor/."""

import hashlib
import inspect
import logging
import os
import threading
import urllib.request
from pathlib import Path

import huggingface_hub.utils as hf_utils
from huggingface_hub import hf_hub_download
from huggingface_hub.errors import (
    GatedRepoError,
    HfHubHTTPError,
    RepositoryNotFoundError,
)
from huggingface_hub.utils import EntryNotFoundError, WeakFileLock
from tqdm.auto import tqdm

_CACHE_DIR = Path.home() / ".cache" / "muscriptor"
_LOGGER = logging.getLogger("huggingface_hub.muscriptor")
_DOWNLOAD_PROGRESS_ENABLED = False


class _DiscardTqdmOutput:
    def write(self, _value: str) -> int:
        return 0

    def flush(self) -> None:
        return None


class _LoggingTqdm(tqdm):
    """Write Hugging Face download progress through its configured logger."""

    def __init__(self, *args, **kwargs):
        kwargs["file"] = _DiscardTqdmOutput()
        super().__init__(*args, **kwargs)

    def display(self, msg=None, pos=None):
        if self.disable:
            return
        rendered = self.__str__() if msg is None else str(msg)
        if rendered.strip():
            _LOGGER.info("download progress: %s", rendered.strip())


def _supports_custom_tqdm() -> bool:
    try:
        parameters = inspect.signature(hf_hub_download).parameters
        return "tqdm_class" in parameters or any(
            parameter.kind is inspect.Parameter.VAR_KEYWORD
            for parameter in parameters.values()
        )
    except (TypeError, ValueError):
        return False


def configure_huggingface_download_logging() -> None:
    """Route future Hub progress bars through the Hugging Face logger."""
    global _DOWNLOAD_PROGRESS_ENABLED
    _DOWNLOAD_PROGRESS_ENABLED = True
    if not _supports_custom_tqdm():
        disable_progress = getattr(hf_utils, "disable_progress_bars", None)
        if disable_progress is not None:
            disable_progress()


def _download_kwargs() -> dict[str, object]:
    if _DOWNLOAD_PROGRESS_ENABLED and _supports_custom_tqdm():
        return {"tqdm_class": _LoggingTqdm}
    return {}


def _http_reporthook(filename: str):
    last_bucket = -1

    def report(block_count: int, block_size: int, total_size: int) -> None:
        nonlocal last_bucket
        if total_size <= 0:
            return
        completed = min(block_count * block_size, total_size)
        bucket = min(20, int(completed / total_size * 20))
        if bucket == last_bucket:
            return
        last_bucket = bucket
        _LOGGER.info(
            "download progress: %s %s/%s bytes %.1f%%",
            filename,
            completed,
            total_size,
            completed / total_size * 100,
        )

    return report


class ModelDownloadError(RuntimeError):
    """Downloading the model weights failed for a reason the user must fix
    (typically missing HuggingFace authentication). The message is meant to
    be shown to the user as-is, without a traceback."""


def _auth_help(repo_id: str) -> str:
    return (
        f"cannot download '{repo_id}' from HuggingFace: the MuScriptor model "
        "weights are gated and require a (free) HuggingFace account.\n\n"
        f"  1. Accept the model license at https://huggingface.co/{repo_id}\n"
        "     (access is granted automatically).\n"
        "  2. Authenticate on this machine, either:\n"
        "       - run: uvx hf auth login\n"
        "       - or set the HF_TOKEN environment variable to a read token\n"
        "         from https://huggingface.co/settings/tokens\n\n"
        "See the 'HuggingFace login' section of the README for details."
    )


def download_if_necessary(url: str | Path) -> Path:
    """Resolve a weights location to a local file, downloading if necessary.

    Args:
        url: Where to find the weights:
            - ``hf://<repo_id>/<path/in/repo>`` — downloaded via huggingface_hub.
            - ``http(s)://…`` — fetched with a plain HTTP GET and cached under
              the cache dir (filename prefixed with a hash of the URL).
            - anything else (a local path, as ``str`` or ``Path``) — used as-is;
              nothing is downloaded, but the file must already exist.

    Returns:
        Path to the local file.
    """
    if isinstance(url, str) and url.startswith("hf://"):
        org, name, hf_filename = url[len("hf://") :].split("/", 2)
        repo_id = f"{org}/{name}"
        try:
            _LOGGER.info("resolving hf://%s/%s", repo_id, hf_filename)
            cached = hf_hub_download(
                repo_id=repo_id,
                filename=hf_filename,
                **_download_kwargs(),
            )
        except (GatedRepoError, RepositoryNotFoundError) as e:
            # What an unauthenticated (or not-yet-approved) client gets back
            # from a gated repo, depending on hub version and repo state.
            raise ModelDownloadError(_auth_help(repo_id)) from e
        except HfHubHTTPError as e:
            if getattr(e.response, "status_code", None) in (401, 403):
                raise ModelDownloadError(_auth_help(repo_id)) from e
            raise
        return Path(cached)

    if isinstance(url, str) and url.startswith(("http://", "https://")):
        # Prefix the cache filename with a hash of the URL so two different URLs
        # that share a filename don't map to the same file.
        _CACHE_DIR.mkdir(parents=True, exist_ok=True)
        filename = url.split("/")[-1].split("?")[0]
        url_hash = hashlib.sha256(url.encode()).hexdigest()[:8]
        dest = _CACHE_DIR / f"{url_hash}_{filename}"
        with WeakFileLock(str(dest) + ".lock"):
            if dest.exists():
                _LOGGER.info("cache hit: %s", dest)
                return dest
            _LOGGER.info("downloading %s", filename)
            # The lock prevents duplicate work; a unique temporary name also
            # keeps interrupted threads from touching each other's partials.
            tmp = dest.with_name(
                f"{dest.name}.part{os.getpid()}-{threading.get_ident()}"
            )
            try:
                urllib.request.urlretrieve(
                    url,
                    tmp,
                    reporthook=_http_reporthook(filename),
                )
                os.replace(tmp, dest)
            finally:
                tmp.unlink(missing_ok=True)
        return dest

    # Local file — nothing to download, just check it's there.
    path = Path(url)
    if not path.exists():
        raise FileNotFoundError(f"weights file not found: {path}")
    return path


def download_companion(url: str | Path, filename: str) -> Path | None:
    """Best-effort fetch of a sibling file from the same ``hf://`` repo.

    Used to grab a model's ``config.json`` next to its weights. Returns the
    local path, or ``None`` if ``url`` isn't an ``hf://`` URL or the file can't
    be fetched — repo/file missing, gated, or offline (so callers can fall back
    to other detection schemes rather than failing the whole load).
    """
    if not (isinstance(url, str) and url.startswith("hf://")):
        return None
    org, name, _ = url[len("hf://") :].split("/", 2)
    try:
        repo_id = f"{org}/{name}"
        _LOGGER.info("resolving hf://%s/%s", repo_id, filename)
        cached = hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            **_download_kwargs(),
        )
    except (EntryNotFoundError, HfHubHTTPError):
        return None
    return Path(cached)
