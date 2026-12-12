"""Moonshine transcription model and transcript dataclasses."""

from __future__ import annotations

import asyncio
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .audio import decode_audio
from .download import BUILDS, DEFAULT_BUILD

SAMPLE_RATE = 16000
CHUNK_SAMPLES = 30 * SAMPLE_RATE
SEARCH_SAMPLES = 4 * SAMPLE_RATE
WINDOW_SAMPLES = SAMPLE_RATE // 10  # 100 ms
MIN_SAMPLES = WINDOW_SAMPLES


@dataclass(frozen=True)
class Word:
    start: float
    end: float
    word: str


@dataclass(frozen=True)
class Segment:
    id: int
    start: float
    end: float
    text: str
    words: tuple[Word, ...]


@dataclass(frozen=True)
class Transcript:
    text: str
    language: str
    duration: float
    segments: tuple[Segment, ...]


class Moonshine:
    """One English Moonshine model, loaded from local ONNX weights."""

    def __init__(self, model: Any, tokenizer: Any, size: str) -> None:
        self._model = model
        self._tokenizer = tokenizer
        self._size = size
        self._lock = asyncio.Lock()

    @classmethod
    async def load(cls, folder: str | os.PathLike, build: str = DEFAULT_BUILD) -> "Moonshine":
        """Load the weights for ``build`` from ``folder`` (downloaded by :func:`download`)."""
        if build not in BUILDS:
            raise ValueError(f"unknown build {build!r}; expected one of {', '.join(BUILDS)}")

        size, _, precision = build.partition("-")
        weights_dir = Path(folder) / "onnx" / "merged" / size / precision
        if not all((weights_dir / name).is_file() for name in ("encoder_model.onnx", "decoder_model_merged.onnx")):
            raise FileNotFoundError(f"Moonshine weights for {build} are missing in {folder}")

        def build_model() -> tuple[Any, Any]:
            # Heavy model import inside the call, off the event loop.
            from moonshine_onnx import MoonshineOnnxModel, load_tokenizer

            return MoonshineOnnxModel(models_dir=str(weights_dir), model_name=f"moonshine/{size}"), load_tokenizer()

        try:
            model, tokenizer = await asyncio.to_thread(build_model)
        except FileNotFoundError:
            raise
        except Exception as exc:
            raise RuntimeError("Moonshine failed to load") from exc
        return cls(model, tokenizer, size)

    async def transcribe(self, audio: bytes, *, language: str | None = None) -> Transcript:
        """Transcribe English audio bytes into a :class:`Transcript`.

        ``language`` must be ``None``, ``""``, ``"auto"`` or ``"en"`` (English only).
        """
        if language is not None and language not in ("", "auto", "en"):
            raise ValueError("Moonshine only supports English")

        samples = await asyncio.to_thread(decode_audio, audio)  # ValueError on bad audio

        async with self._lock:
            try:
                segments = await asyncio.to_thread(self._transcribe, samples)
            except Exception as exc:
                raise RuntimeError("Moonshine could not transcribe the audio") from exc

        text = " ".join(segment.text for segment in segments)
        return Transcript(
            text=text,
            language="en",
            duration=round(len(samples) / SAMPLE_RATE, 2),
            segments=tuple(segments),
        )

    def _transcribe(self, samples: np.ndarray) -> list[Segment]:
        segments: list[Segment] = []
        start = 0
        while start < len(samples):
            end = min(start + CHUNK_SAMPLES, len(samples))
            if end < len(samples):
                # Cut long clips at a quiet 100 ms window near the chunk boundary.
                windows = samples[end - SEARCH_SAMPLES:end].reshape(-1, WINDOW_SAMPLES)
                quietest = int(np.abs(windows).mean(axis=1).argmin())
                end = end - SEARCH_SAMPLES + quietest * WINDOW_SAMPLES + WINDOW_SAMPLES // 2
            piece = samples[start:end]
            if len(piece) < MIN_SAMPLES:
                piece = np.pad(piece, (0, MIN_SAMPLES - len(piece)))
            max_tokens = max(8, (end - start) * 6 // SAMPLE_RATE)
            tokens = self._model.generate(piece[None], max_len=max_tokens)
            text = self._tokenizer.decode_batch(tokens)[0].strip()
            if text:
                segments.append(
                    Segment(
                        id=len(segments),
                        start=round(start / SAMPLE_RATE, 2),
                        end=round(end / SAMPLE_RATE, 2),
                        text=text,
                        words=(),
                    )
                )
            start = end
        return segments
