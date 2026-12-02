# Audio8 0.1B INT8 ONNX Runtime

This directory is a self-contained runtime for the
`Audio8/audio8-TTS-0.1B-ONNX-INT8` export. It is intentionally separate from
the existing `onnx_runtime/` implementation, which targets the incompatible
0.6B INT4 graph.

## License

The runtime code uses [Apache License 2.0](../LICENSE). The 0.1B ONNX INT8
model export uses the same **Audio8 Community License v1.0** as the original
0.1B checkpoint. The runtime's Apache 2.0 license does not apply to the model
weights. See the [0.1B license guide](../guides/models/preview-0.1b.md#license)
for commercial-use conditions and the
[ONNX model LICENSE](https://huggingface.co/Edge0/audio8-TTS-0.1B-ONNX-INT8/blob/main/LICENSE)
for the complete terms.

## Why this runtime is separate

The 0.1B checkpoint uses a Falcon-H1 hybrid slow graph. The graph accepts one
`[1, 11, 1]` token column and carries four recurrent tensors between calls:

```text
cache_keys    [24, 1, 2, 2048, 64]
cache_values  [24, 1, 2, 2048, 64]
conv_states   [24, 1, 896, 4]
ssm_states    [24, 1, 24, 32, 64]
```

The implementation below performs prompt prefill one position at a time,
updates the returned state deltas, maps the compact 4097-way semantic logits,
then runs the four-layer Fast AR codebook graph and the FP16 codec decoder.

## Install

Python 3.10 or newer is supported, including the Python 3.10 environment used
by the Jetson issue report. From this directory:

```bash
python3 -m pip install -U "huggingface_hub[cli]"
hf download Audio8/audio8-TTS-0.1B-ONNX-INT8 --local-dir model
bash setup.sh
python scripts/register_default_voice.py
```

On Windows, use the native PowerShell entry points instead of `setup.sh`:

```powershell
py -3 -m pip install -U huggingface_hub
hf download Audio8/audio8-TTS-0.1B-ONNX-INT8 --local-dir model
.\setup.ps1
.\.venv\Scripts\python.exe scripts\register_default_voice.py
```

If PowerShell blocks local scripts, run them with
`powershell -ExecutionPolicy Bypass -File .\setup.ps1`.

The model directory must contain:

```text
model/
|- LICENSE
|- slow_ar_int8.onnx(.data)
|- fast_ar_int8.onnx(.data)
|- codec_decoder_fp16.onnx(.data)
|- runtime_manifest.json
|- reference_codes.npy
|- tokenizer/tokenizer.json
`- registration/
   |- codec_encoder_fp16.onnx(.data)        (optional)
   `- registration_manifest.json             (optional)
```

`register_default_voice.py` only uses `reference_codes.npy` and does not load
the optional encoder. To register a new voice from audio, use the service API
after the optional `registration/` files have been downloaded.

## CLI

```bash
bash run_infer.sh \
  --text "这是一个中文测试" \
  --voice default \
  --max-new-tokens 128 \
  --output outputs/test.wav
```

The command also writes `outputs/test.npy` with generated codes shaped
`[10, frames]`.

The equivalent Windows command is:

```powershell
.\run_infer.ps1 `
  --text "这是一个中文测试" `
  --voice default `
  --max-new-tokens 128 `
  --output outputs\test.wav
```

Set `ARKTTS_MODEL_DIR` or `ARKTTS_VOICES_DIR` to use another location. The
runtime always selects `CPUExecutionProvider`; GPU execution is outside the
scope of this export.

## Speed options

Three optional speedups, measured on a Jetson AGX Thor (14 Arm cores) with four sentences of 6–9 s:

- **Voice prefix cache (always on).** The prompt up to the target text (system prompt, reference
  text, reference codes) is the same for every request with a voice, so the slow model's state
  after it is cached per voice (four voices by default). A request then prefills only its own
  text: about 30 positions instead of about 180. Output is bit-identical (`tests/test_prefix_cache.py`).
- **CPU codec decoder.** `python scripts/optimize_codec.py --model-dir model` (needs `pip install onnx`)
  writes `model/codec_decoder_fp32.onnx`: the decoder in fp32 with the Snake activations' `sin^2`
  computed by a vectorizable polynomial. The runtime uses it automatically when present
  (`--codec-precision fp16` selects the shipped decoder). Thor, 8 threads: decoder RTF 0.95 -> 0.71;
  log-mel difference to the fp16 decoder 0.18 dB.
- **Pipelined decoding (`--pipeline`, `iter_audio()`).** Decodes 24-frame chunks while the codes are
  generated. The decoder attends far back, so each chunk is decoded with 128 frames of left context
  (shorter context audibly changes the output); that costs 3–5x the decoder work, so it pays off
  only with the decoder on a GPU: `--codec-device cuda` with `onnxruntime-gpu` installed instead of
  `onnxruntime`.

| Thor, mean of 4 sentences | RTF | time to first audio |
| --- | --- | --- |
| shipped runtime, 8 threads | 2.96 | 20.2 s |
| prefix cache + fp32 codec, CPU only (`--threads 8 --codec-threads 12`) | 1.76 | 12.1 s |
| same, `--pipeline` on the CPU (`--threads 4 --codec-threads 10`) | 3.03 | 2.7 s |
| prefix cache + `--pipeline --codec-device cuda --threads 4` | 1.17 | 1.7 s |

The remaining limit is the slow model's step, about 24 ms on Thor whatever the thread count: most of
it is the graph's many small operators and the `ScatterND` that writes each step into the full
2048-position KV cache, not matrix math. Going faster than real time needs a re-exported slow graph.

## Local HTTP service

The service includes the same local browser UI as the 0.6B ONNX runtime. Open
`http://127.0.0.1:8024` after startup to enter text, select a voice, play or
download WAV output, register a reference voice, inspect memory, and reload
the runtime. The developer API remains available at `/docs`.

```bash
bash start_server.sh
curl http://127.0.0.1:8024/api/health
curl http://127.0.0.1:8024/api/tts \
  -H 'Content-Type: application/json' \
  -d '{"text":"你好，这是一个测试。","voice_name":"default"}' \
  -o outputs/api.wav
```

The service exposes `/api/tts`, `/api/tts/stream`, `/api/tts/cancel`,
`/api/voices`, `/api/voices/register`, `/api/registration/status`, and the
OpenAI-compatible `/v1/audio/speech`. Stop it with `bash stop_server.sh`.

On Windows PowerShell, use the managed wrappers:

```powershell
.\start_server.ps1
Invoke-WebRequest http://127.0.0.1:8024/api/health
.\stop_server.ps1
```

## Verification

```bash
"$PWD/.venv/bin/python" -m pytest -q tests
```

On Windows:

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests
```

`test_contract.py` checks the exact input/output names and shapes when
`ARKTTS_MODEL_DIR` points at a downloaded model. Without model files it skips
the ONNX-dependent check; the pure prompt and state-shape tests still run.

The 0.1B model and this runtime are intended for local, authorized voice
generation. Obtain consent before cloning a voice and disclose synthetic audio
where appropriate.
