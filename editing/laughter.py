"""YAMNet 笑声 onset 检测（零付费本地 ONNX）。

模型：Google YAMNet（Apache-2.0，tensorflow/models research/audioset/yamnet）
ONNX 转换 audiomagic/yamnet-onnx，权重未改，mel 前端在图内，
输入 16kHz 单声道波形，输出帧级 521 类分数（帧长 0.96s，步进 0.48s）。
Laughter 类索引 13（yamnet_class_map.csv）。
实测见 hidden_files/highlight-v3/step3-laughter.md：
高特异低召回——触发是强反应证据，未触发不排除 payoff。
"""
import os
import subprocess
from pathlib import Path

LAUGHTER_IDX = 13
FRAME_HOP_S = 0.48
DEFAULT_MODEL = Path(__file__).parent / "models" / "yamnet.onnx"

_session = None


def _get_session(model_path=None):
    global _session
    if _session is None:
        import onnxruntime as ort
        path = model_path or os.environ.get("YAMNET_ONNX") or DEFAULT_MODEL
        if not Path(path).exists():
            raise FileNotFoundError(f"YAMNet 模型不存在: {path}")
        _session = ort.InferenceSession(
            str(path), providers=["CPUExecutionProvider"])
    return _session


def laughter_series(waveform_16k, model_path=None):
    """波形 -> [(t_s, laughter_score)] 帧级序列。"""
    import numpy as np
    sess = _get_session(model_path)
    scores = sess.run(None, {"waveform": np.asarray(
        waveform_16k, dtype=np.float32)})[0]
    return [(round(i * FRAME_HOP_S, 2), float(scores[i, LAUGHTER_IDX]))
            for i in range(len(scores))]


def laughter_onsets(series, thresh=0.1, min_gap_s=2.0):
    """阈值段首时刻为 onset，返回 [(t_s, peak_score)]，近距合并取强。"""
    runs, i = [], 0
    while i < len(series):
        if series[i][1] >= thresh:
            j = i
            while j < len(series) and series[j][1] >= thresh:
                j += 1
            runs.append((series[i][0], max(v for _, v in series[i:j])))
            i = j
        else:
            i += 1
    merged = []
    for t, s in runs:
        if merged and t - merged[-1][0] < min_gap_s:
            if s > merged[-1][1]:
                merged[-1] = (merged[-1][0], s)
        else:
            merged.append((t, s))
    return merged


def detect_laughter_onsets(media_path, thresh=0.1, model_path=None):
    """媒体文件 -> 笑声 onset [(t_s, peak)]。ffmpeg 解 16k 单声道。"""
    import numpy as np
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(media_path), "-vn",
         "-ac", "1", "-ar", "16000", "-f", "s16le", "-"],
        capture_output=True, check=True).stdout
    wave = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768
    return laughter_onsets(laughter_series(wave, model_path), thresh)
