# Local ASR Recorder

一个本地录音转文字应用，支持上传录音、调用本地 ASR 模型转写、按说话人整理原文，并用本地轻量摘要算法生成会议纪要。

## 当前部署

已部署 `FunAudioLLM/Fun-ASR-Nano-2512`：

- 模型目录：`H:\asr\models\Fun-ASR-Nano-2512`
- 官方推理代码：`H:\asr\vendor\Fun-ASR\model.py`
- 本地 FFmpeg：`H:\asr\bin\ffmpeg.exe`
- Python 环境：`H:\asr\.venv`
- 默认引擎：`funasr-nano`

模型和虚拟环境不会提交到 Git。新机器拉取仓库后先执行：

```powershell
git submodule update --init --recursive
.\download_funasr_nano.ps1
```

模型来源：

- Hugging Face：`FunAudioLLM/Fun-ASR-Nano-2512`
- 官方代码：`https://github.com/FunAudioLLM/Fun-ASR.git`

## 运行

推荐使用脚本启动：

```powershell
.\start_funasr_nano.ps1
```

然后打开：

```text
http://127.0.0.1:8000
```

等价手动启动方式：

```powershell
$env:ASR_ENGINE="funasr-nano"
$env:ASR_MODEL_PATH="H:\asr\models\Fun-ASR-Nano-2512"
$env:ASR_REMOTE_CODE="H:\asr\vendor\Fun-ASR\model.py"
$env:ASR_DEVICE="cpu"
$env:PYTHONIOENCODING="utf-8"
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

## 功能

- 本地 ASR：当前使用 `Fun-ASR-Nano-2512`。
- 异步任务：上传后立即返回任务 ID，后台转写，记录开始时间、结束时间和耗时。
- 讲话人识别：工具层基于音频片段特征做本地聚类，输出 `发言人 1/2/...`。
- 原文记录：保留时间戳、说话人、原文片段。
- 会议纪要：生成摘要、要点、决策、待办、问题和发言统计。
- Markdown 导出：结果页可导出纪要和原文。

任务记录会写入：

```text
H:\asr\data\tasks
```

## 配置项

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `ASR_ENGINE` | `funasr-nano` | `funasr-nano`、`transformers` 或 `faster-whisper` |
| `ASR_MODEL_PATH` | `H:\asr\models\Fun-ASR-Nano-2512` | 本地 ASR 模型目录 |
| `ASR_REMOTE_CODE` | `H:\asr\vendor\Fun-ASR\model.py` | FunASR Nano 官方推理代码 |
| `ASR_DEVICE` | 自动 | `cpu` / `cuda` / `cuda:0` |
| `ASR_LANGUAGE` | `zh` | 默认识别语言，FunASR Nano 会映射为 `中文` |
| `ASR_CHUNK_SECONDS` | `20` | FunASR Nano 长录音分块秒数，低内存机器可调到 `10` 或 `15` |
| `DIARIZATION_MAX_SPEAKERS` | `8` | 自动说话人聚类的最大人数 |
| `SUMMARY_MODEL_PATH` | 自动查找本机缓存 | 本地 sentence-transformers 模型目录 |
| `MAX_UPLOAD_MB` | `500` | 单文件上传大小 |

## 注意

- Fun-ASR-Nano-2512 是 800M 参数模型，当前 CPU 样例推理约 1x 实时率，差笔记本可以跑，但不会像 Vosk/Whisper tiny 那样轻。
- 官方模型卡目前没有内置说话人分离；本项目继续使用工具层的本地聚类做说话人标注。
- 说话人数不是 FunASR Nano 的能力限制。当前工具层默认最多聚类 8 人，人数越多误分风险越高。
- 长录音会自动按 `ASR_CHUNK_SECONDS` 分块转写，避免一次性分配十几 GB 内存。
- FunASR 加载时会打印一些 `miss key in ckpt` 警告，当前官方示例和本项目验证都能正常输出文本。
