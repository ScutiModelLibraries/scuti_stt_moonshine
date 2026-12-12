# Changelog

## 0.1.0

The Moonshine service became a transcription library (`scuti-stt-moonshine`).

- `Moonshine.load(folder, build)` and `Moonshine.transcribe(audio, *, language)` replace the HTTP service.
- `download(folder, build, *, client)` downloads ONNX weights from Hugging Face.
- English only; `words` is always empty; chunking at quiet points kept from the worker.
- The service is at git tag `service-final`.
