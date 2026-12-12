# scuti_stt_moonshine

English transcription with local Moonshine ONNX weights on the CPU. No web server — import it and call it:

```python
import asyncio
from scuti_stt_moonshine import Moonshine, download


async def main() -> None:
    # Download the default (tiny-quantized) weights once.
    await download("./models")
    model = await Moonshine.load("./models")
    transcript = await model.transcribe(b"...")
    print(transcript.text)


asyncio.run(main())
```

## Install

```bash
uv add "scuti-stt-moonshine @ git+https://github.com/ScutiModelLibraries/scuti_stt_moonshine.git"
```

## Layout

- `src/scuti_stt_moonshine/` — the library package
- `pyproject.toml` — hatchling build, `requires-python = ">=3.12"`
- `AGENTS.md` — layout and rules; `CLAUDE.md` imports it (`@AGENTS.md`)

## Rules

- This is a library, not a service: no web server, admin page, tokens, settings files or Docker.
- Public calls that load, infer or download are `async`; blocking work runs with `asyncio.to_thread`.
- Heavy model packages are imported inside functions, so importing the package stays fast.
- One `asyncio.Lock` guards inference on a loaded instance, so calls run one at a time.
- Errors are standard: `ValueError` for bad input, `FileNotFoundError` for missing weights, `RuntimeError` when the engine fails.
- English only: `language` must be `None`, `""`, `"auto"` or `"en"`, else `ValueError`.
