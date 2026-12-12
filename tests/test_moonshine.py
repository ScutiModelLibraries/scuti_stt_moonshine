import asyncio
import sys
import types

import httpx
import pytest


def _handler(request):
    if request.url.host != "cdn.test":
        return httpx.Response(302, headers={"location": "https://cdn.test" + request.url.path})
    return httpx.Response(200, content=b"weights")


@pytest.fixture
def hub(monkeypatch):
    """Every AsyncClient, the library's own or the caller's, talks to the fake hub."""
    real = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient",
                        lambda *a, **kw: real(*a, transport=httpx.MockTransport(_handler), **kw))


def check_download(download, build, expected, folder):
    async def go():
        await download(folder / "own", build)
        async with httpx.AsyncClient() as client:
            await download(folder / "passed", build, client=client)

    asyncio.run(go())
    for root in ("own", "passed"):
        for name in expected:
            assert (folder / root / name).read_bytes() == b"weights"
    assert not list(folder.rglob("*.part"))
    with pytest.raises(ValueError):
        asyncio.run(download(folder, "../nope"))

import io
import wave

import numpy as np

from scuti_stt_moonshine import Moonshine, download

FILES = ["onnx/merged/tiny/quantized/encoder_model.onnx", "onnx/merged/tiny/quantized/decoder_model_merged.onnx"]


def _wav(seconds):
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(b"\x00\x00" * int(16000 * seconds))
    return buffer.getvalue()


def test_download(hub, tmp_path):
    check_download(download, "tiny-quantized", FILES, tmp_path)


def test_download_error_is_runtime_error(tmp_path):
    async def go():
        transport = httpx.MockTransport(lambda r: httpx.Response(404))
        async with httpx.AsyncClient(transport=transport) as client:
            with pytest.raises(RuntimeError):
                await download(tmp_path, client=client)

    asyncio.run(go())


def test_long_audio_is_cut_and_bad_input_refused(monkeypatch, hub, tmp_path):
    class Model:
        def __init__(self, **kw):
            pass

        def generate(self, piece, max_len):
            return [[1]]

    tokenizer = types.SimpleNamespace(decode_batch=lambda tokens: ["hi"])
    monkeypatch.setitem(sys.modules, "moonshine_onnx", types.SimpleNamespace(
        MoonshineOnnxModel=Model, load_tokenizer=lambda: tokenizer))

    async def go():
        await download(tmp_path)
        model = await Moonshine.load(tmp_path)
        result = await model.transcribe(_wav(65))
        assert result.duration == 65 and len(result.segments) == 3 and result.text == "hi hi hi"
        with pytest.raises(ValueError):
            await model.transcribe(_wav(1), language="fr")
        with pytest.raises(ValueError):
            await model.transcribe(b"not audio")

    asyncio.run(go())
