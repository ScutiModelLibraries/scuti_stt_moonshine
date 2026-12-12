"""Download Moonshine ONNX weights from Hugging Face."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path

import httpx

BUILDS = ("tiny-quantized", "tiny-float", "base-quantized", "base-float")
DEFAULT_BUILD = "tiny-quantized"

_BASE_URL = "https://huggingface.co/moonshine-ai/moonshine/resolve/main/"

# The two weight files for every build, at their relative path under the repo.
_FILES = ("encoder_model.onnx", "decoder_model_merged.onnx")


def _split_build(build: str) -> tuple[str, str]:
    """Split a build name into ``(size, precision)``."""
    size, _, precision = build.partition("-")
    return size, precision


async def download(
    folder: str | os.PathLike,
    build: str = DEFAULT_BUILD,
    *,
    client: httpx.AsyncClient | None = None,
) -> Path:
    """Download the weights for ``build`` into ``folder``.

    Returns ``Path(folder)``. Files that already exist are skipped.
    """
    if build not in BUILDS:
        raise ValueError(f"unknown build {build!r}; expected one of {', '.join(BUILDS)}")

    size, precision = _split_build(build)
    dest = Path(folder)
    dest.mkdir(parents=True, exist_ok=True)

    own_client = client is None
    if client is None:
        client = httpx.AsyncClient(timeout=httpx.Timeout(300.0, connect=10.0))
    try:
        for name in _FILES:
            rel = f"onnx/merged/{size}/{precision}/{name}"
            await _download_file(client, _BASE_URL + rel, dest / rel)
        return dest
    finally:
        if own_client:
            await client.aclose()


async def _download_file(client: httpx.AsyncClient, url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file():
        return  # skip files that already exist

    part = dest.with_suffix(dest.suffix + ".part")
    try:
        async with client.stream("GET", url, follow_redirects=True) as response:
            response.raise_for_status()
            with part.open("wb") as handle:
                async for chunk in response.aiter_bytes(1 << 20):
                    await asyncio.to_thread(handle.write, chunk)
        os.replace(part, dest)
    except (httpx.HTTPError, OSError) as exc:
        part.unlink(missing_ok=True)
        raise RuntimeError(f"failed to download {dest.name}") from exc
    except BaseException:
        try:
            if part.is_file():
                part.unlink()
        except OSError:
            pass
        raise
