# scuti_stt_moonshine

English transcription library built on local Moonshine ONNX weights (CPU). Import it and call it — no web server, admin page, tokens, settings files or Docker.

## Layout

- `pyproject.toml` — hatchling, `requires-python = ">=3.12"`, version `0.1.0`, src layout, only the named dependencies.
- `src/scuti_stt_moonshine/` — the package; `__init__.py` exports the public names.
- `README.md` — what it does, `uv add` install, one runnable `asyncio` example.
- `AGENTS.md` — this file; `CLAUDE.md` is exactly `@AGENTS.md`.
- `CHANGELOG.md` — one `0.1.0` entry: the service became a library (service tag `service-final`).
- `LICENSE` and `.gitignore` stay as they are.

## Rules

- A library loads and runs one model. Public calls that load, infer or download are `async`; run blocking work with `asyncio.to_thread`.
- An instance holding a model guards inference with one `asyncio.Lock`.
- Import heavy model packages inside functions, so importing the package stays fast.
- Errors are standard: `ValueError` bad input, `FileNotFoundError` missing weights, `RuntimeError` engine failure; messages hold no secrets, chain the cause.
- No shared base package and no imports from LocalRouter. Copying a small helper is fine.
- English only: `language` must be `None`, `""`, `"auto"` or `"en"`, else `ValueError`.
- `BUILDS = ("tiny-quantized", "tiny-float", "base-quantized", "base-float")`; `DEFAULT_BUILD = "tiny-quantized"`.
- `download(folder, build, *, client)` streams weights from Hugging Face into `onnx/merged/<size>/<precision>/`.
- `Moonshine.load(folder, build=DEFAULT_BUILD)` → `Moonshine`; `transcribe(audio, *, language=None)` → `Transcript`.
- `words` is always `()`.
