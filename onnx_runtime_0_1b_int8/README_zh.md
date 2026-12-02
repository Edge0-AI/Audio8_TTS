# Audio8 0.1B INT8 ONNX Runtime

这是 `Audio8/audio8-TTS-0.1B-ONNX-INT8` 的独立 CPU ONNX Runtime。它放在
单独目录中，因为仓库现有的 `onnx_runtime/` 是给 0.6B INT4 图使用的，不能
直接处理 0.1B Falcon-H1 hybrid 图。

## 许可

运行时代码采用 [Apache License 2.0](../LICENSE)。0.1B ONNX INT8 模型导出与
原始 0.1B 权重采用相同的 **Audio8 Community License v1.0**。运行时的 Apache 2.0
许可不适用于模型权重。商业使用条件见 [0.1B 许可说明](../guides/models/preview-0.1b_zh.md#许可)，
完整条款见 [ONNX 模型附带的 LICENSE](https://huggingface.co/Edge0/audio8-TTS-0.1B-ONNX-INT8/blob/main/LICENSE)。

## 运行时说明

0.1B Slow AR 每次只接受一个 `[1, 11, 1]` token column，并且要在调用之间保存：

```text
cache_keys    [24, 1, 2, 2048, 64]
cache_values  [24, 1, 2, 2048, 64]
conv_states   [24, 1, 896, 4]
ssm_states    [24, 1, 24, 32, 64]
```

本实现会逐位置执行 prompt prefill，写回 Slow AR 返回的 state delta，处理
4097 维 compact semantic logits，然后调用四层 Fast AR 和 FP16 codec decoder。

## 安装

支持 Python 3.10 及以上版本，Jetson issue 中的 Python 3.10 也可以使用：

```bash
python3 -m pip install -U "huggingface_hub[cli]"
hf download Audio8/audio8-TTS-0.1B-ONNX-INT8 --local-dir model
bash setup.sh
python scripts/register_default_voice.py
```

Windows 用户请使用 PowerShell 脚本，不需要运行 `setup.sh`：

```powershell
py -3 -m pip install -U huggingface_hub
hf download Audio8/audio8-TTS-0.1B-ONNX-INT8 --local-dir model
.\setup.ps1
.\.venv\Scripts\python.exe scripts\register_default_voice.py
```

如果 PowerShell 禁止执行本地脚本，可以运行：
`powershell -ExecutionPolicy Bypass -File .\setup.ps1`。

模型文件放在本目录的 `model/` 下。`registration/` 下的 encoder 是可选的，
只在从音频注册新音色时需要。默认音色脚本只读取 `reference_codes.npy`。

## 命令行推理

```bash
bash run_infer.sh \
  --text "这是一个中文测试" \
  --voice default \
  --max-new-tokens 128 \
  --output outputs/test.wav
```

同时会生成 `[10, frames]` 形状的 `outputs/test.npy`。模型或音色放在其他位置时，
可设置 `ARKTTS_MODEL_DIR`、`ARKTTS_VOICES_DIR`。

Windows PowerShell 推理命令：

```powershell
.\run_infer.ps1 `
  --text "这是一个中文测试" `
  --voice default `
  --max-new-tokens 128 `
  --output outputs\test.wav
```

## 提速选项

以下数据在 Jetson AGX Thor（14 个 Arm 核）上测得，4 句 6–9 秒的文本取平均：

- **音色前缀缓存（默认开启）**：目标文本之前的提示（系统提示、参考文本、参考音频编码）对同一个音色是固定的，运行时按音色缓存 slow 模型在这部分之后的状态（默认 4 个音色）。每次请求只预填自己的文本，约 30 个位置，原来约 180 个。输出逐位相同（见 `tests/test_prefix_cache.py`）。
- **CPU 解码器**：`python scripts/optimize_codec.py --model-dir model`（需要 `pip install onnx`）会生成 `model/codec_decoder_fp32.onnx`：解码器转成 fp32，Snake 激活里的 `sin^2` 改用可向量化的多项式计算。文件存在时运行时自动使用（`--codec-precision fp16` 切回原版）。Thor 8 线程：解码 RTF 0.95 → 0.71；与 fp16 原版的对数梅尔谱差 0.18 dB。
- **流水线解码（`--pipeline`、`iter_audio()`）**：一边生成编码，一边按 24 帧一块解码。解码器会回看很远，每块要带 128 帧左侧上下文（上下文短了输出会明显变化），解码工作量变成 3–5 倍，所以只有解码器放在 GPU 上才划算：装 `onnxruntime-gpu`（不要装 `onnxruntime`），加 `--codec-device cuda`。

| Thor，4 句平均 | RTF | 拿到第一段音频 |
| --- | --- | --- |
| 原版，8 线程 | 2.96 | 20.2 秒 |
| 前缀缓存 + fp32 解码器，纯 CPU（`--threads 8 --codec-threads 12`） | 1.76 | 12.1 秒 |
| 同上，CPU 上加 `--pipeline`（`--threads 4 --codec-threads 10`） | 3.03 | 2.7 秒 |
| 前缀缓存 + `--pipeline --codec-device cuda --threads 4` | 1.17 | 1.7 秒 |

剩下的瓶颈是 slow 模型每一步约 24 ms，在 Thor 上加线程也不变：大部分是图里大量的小算子，以及每步把结果写进整块 2048 长度 KV 缓存的 `ScatterND`，而不是矩阵计算。要做到快于实时，需要重新导出 slow 模型的图。

## HTTP 服务

服务同时提供与 0.6B ONNX Runtime 相同的本地网页界面。启动后打开
`http://127.0.0.1:8024`，即可输入文本、选择音色、播放或下载 WAV、注册参考音色、
查看内存状态和重新加载运行时；开发者 API 文档仍在 `/docs`。

```bash
bash start_server.sh
curl http://127.0.0.1:8024/api/health
```

服务提供 `/api/tts`、`/api/tts/stream`、`/api/tts/cancel`、音色查询和注册接口，
以及兼容 OpenAI 的 `/v1/audio/speech`。使用 `bash stop_server.sh` 停止服务。

Windows PowerShell 使用：

```powershell
.\start_server.ps1
Invoke-WebRequest http://127.0.0.1:8024/api/health
.\stop_server.ps1
```

## 测试

```bash
"$PWD/.venv/bin/python" -m pytest -q tests
```

Windows：

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests
```

请在获得授权后进行音色克隆，并在适当场景披露合成音频。
