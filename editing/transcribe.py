"""中文转写 + 选句（决策 11：自建流水线，借 FunClip 的转写/选句思路）。

识别逻辑（2026-12-21 用户要求 GitHub 优质项目替换，字幕文字逐字校对）：
- 主识别 SenseVoiceSmall int8（FunAudioLLM/SenseVoice，k2-fsa/sherpa-onnx
  ONNX 运行时，本地 CPU，中文强、逐字时间戳，模型 engine/.models/sense-voice-int8）。
- 交叉核对 Groq Whisper large-v3（免费层，凭据走 custom.groq 安全连接器）。
- consensus 后端：两路文本不一致、或 Whisper 出现零时长词（幻觉字，如
  「老婆都不好意思」中时长 0 的「婆」）时标记 audit 供逐字校对，
  不再单路 ASR 直接定字幕。本地 faster-whisper 兜底。
config.json transcription.backend 控制默认（consensus/sensevoice/groq/local）。
线程数（P0-2，共享约 1.5 核）：transcription.sensevoice_num_threads /
whisper_cpu_threads / whisper_num_workers 可配，缺字段/非法值回保守
默认 2/2/1；本地 ASR 入口持 CPU 重任务锁，Groq 网络等待不占锁。
选句：纯函数，在转写句段上找模板时长内的高光窗——
口播密度高、带感叹/疑问/笑点标记、停顿少的窗口优先；结果透明可测。
"""
import json
import os
import time
from pathlib import Path

ENGINE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = ENGINE_DIR / ".models"
GROQ_MODEL = "whisper-large-v3"
SENSEVOICE_DIR = MODEL_DIR / "sense-voice-int8"


def _load_config():
    try:
        return json.loads(
            (ENGINE_DIR / "config.json").read_text(encoding="utf-8"))
    except Exception:
        return {}


def _config_backend():
    return _load_config().get("transcription", {}).get("backend", "local")


# 保守默认（P0-2）：有效算力约 1.5 核，SenseVoice 不再固定 4 线程，
# faster-whisper 显式限 cpu_threads 且单 worker。未做 1/2 线程基准，
# 不宣称提速；基准后只改 config.json 对应键即可。
THREAD_DEFAULTS = {"sensevoice_num_threads": 2,
                   "whisper_cpu_threads": 2,
                   "whisper_num_workers": 1}


def _positive_int(value, default):
    if isinstance(value, bool):
        return default
    try:
        value = int(value)
    except (TypeError, ValueError):
        return default
    return value if value >= 1 else default


def _resolve_thread_settings(cfg=None):
    """config -> 线程设置。旧配置缺字段/非法值回保守默认，不崩，
    也不把 0（库默认=吃满全部核）放行。纯函数可测。"""
    section = (cfg or {}).get("transcription") or {}
    return {key: _positive_int(section.get(key), default)
            for key, default in THREAD_DEFAULTS.items()}


def _extract_audio_mp3(path):
    """ffmpeg 提 16k 单声道 mp3 临时文件（25s 约 0.2MB，远低于 Groq 25MB 上限）。

    成功时返回路径、由调用方（transcribe_groq 的 finally）删除；
    ffmpeg 失败/超时/缺失等异常时路径不返回，本函数须自清，
    不留孤儿 .mp3（P2-1）。
    """
    import subprocess
    import tempfile
    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tf:
        mp3_path = tf.name
    try:
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-i", str(path),
             "-vn", "-ac", "1", "-ar", "16000", "-b:a", "64k", mp3_path],
            check=True, capture_output=True, timeout=300)
    except BaseException:
        Path(mp3_path).unlink(missing_ok=True)
        raise
    return mp3_path


def parse_groq_response(data):
    """Groq verbose_json -> 引擎统一格式（segments + words）。纯函数可测。"""
    segments = [{"start": round(s["start"], 2), "end": round(s["end"], 2),
                 "text": s["text"].strip()}
                for s in data.get("segments", []) if s["text"].strip()]
    words = [{"start": round(w["start"], 2), "end": round(w["end"], 2),
              "word": w["word"].strip()}
             for w in data.get("words", []) if w["word"].strip()]
    return {"segments": segments, "words": words,
            "language": data.get("language", "zh"),
            "duration_s": round(data.get("duration", 0), 2),
            "model": data.get("_model", GROQ_MODEL), "backend": "groq",
            "latency_s": data.get("_latency_s")}


def transcribe_groq(path, language="zh", prompt=None):
    """Groq Whisper 逐词转写。凭据经安全连接器 surrogate 注入，不落盘。"""
    import sys
    import urllib.request
    import uuid
    sys.path.insert(0, "/opt/muse/skills/custom-connector-setup/bin")
    from dynamic_credentials import add_surrogate_to_request, read_json_response

    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *args):
            raise RuntimeError("redirect refused, verify the endpoint")

    mp3_path = _extract_audio_mp3(path)
    try:
        boundary = uuid.uuid4().hex
        fields = [("model", GROQ_MODEL), ("language", language),
                  ("response_format", "verbose_json"), ("temperature", "0"),
                  ("timestamp_granularities[]", "word"),
                  ("timestamp_granularities[]", "segment")]
        if prompt:
            fields.append(("prompt", prompt))
        body = b""
        for name, value in fields:
            body += (f"--{boundary}\r\nContent-Disposition: form-data; "
                     f"name=\"{name}\"\r\n\r\n{value}\r\n").encode()
        body += (f"--{boundary}\r\nContent-Disposition: form-data; "
                 f"name=\"file\"; filename=\"audio.mp3\"\r\n"
                 f"Content-Type: audio/mpeg\r\n\r\n").encode()
        body += Path(mp3_path).read_bytes() + f"\r\n--{boundary}--\r\n".encode()
        request = urllib.request.Request(
            "https://api.groq.com/openai/v1/audio/transcriptions", data=body,
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}",
                     "User-Agent": "groq-python/0.37.1",
                     "Accept": "application/json"})
        add_surrogate_to_request(request, "custom.groq",
                                 allowed_hosts=["api.groq.com"])
        t0 = time.time()
        with urllib.request.build_opener(NoRedirect()).open(
                request, timeout=180) as response:
            data = read_json_response(response)
        data["_latency_s"] = round(time.time() - t0, 2)
        data["_model"] = GROQ_MODEL
        return parse_groq_response(data)
    finally:
        Path(mp3_path).unlink(missing_ok=True)


def parse_sensevoice_result(text, tokens, timestamps):
    """SenseVoice tokens+逐字时间戳 -> 统一格式。纯函数可测。
    按标点分句，句起止取首末字时间戳（末字 +0.3s 估时长）。"""
    words, segments, cur = [], [], []
    for tok, ts in zip(tokens, timestamps):
        tok = tok.strip()
        if not tok:
            continue
        if tok in "，。！？、；：,.!?;:":
            if cur:
                segments.append({"start": cur[0]["start"],
                                 "end": round(cur[-1]["start"] + 0.3, 2),
                                 "text": "".join(w["word"] for w in cur)})
                cur = []
            continue
        w = {"start": round(float(ts), 2), "end": round(float(ts) + 0.3, 2),
             "word": tok}
        words.append(w)
        cur.append(w)
    if cur:
        segments.append({"start": cur[0]["start"],
                         "end": round(cur[-1]["start"] + 0.3, 2),
                         "text": "".join(w["word"] for w in cur)})
    return {"segments": segments, "words": words, "language": "zh",
            "model": "SenseVoiceSmall-int8", "backend": "sensevoice",
            "text": text}


def transcribe_sensevoice(path, language="zh", num_threads=None,
                          cpu_lock_path=None):
    """本地 SenseVoice（sherpa-onnx）逐字转写，无网络无费用。
    CPU 重任务：持跨进程锁（CLI edit 已持锁时同进程计数重入）。"""
    from runtime.resource_lock import cpu_heavy_lock
    with cpu_heavy_lock(cpu_lock_path):
        return _transcribe_sensevoice_locked(
            path, language=language, num_threads=num_threads)


def _transcribe_sensevoice_locked(path, language="zh", num_threads=None):
    import sherpa_onnx
    if num_threads is None:
        num_threads = _resolve_thread_settings(
            _load_config())["sensevoice_num_threads"]
    else:
        num_threads = _positive_int(
            num_threads, THREAD_DEFAULTS["sensevoice_num_threads"])
    t0 = time.time()
    rec = sherpa_onnx.OfflineRecognizer.from_sense_voice(
        model=str(SENSEVOICE_DIR / "model.int8.onnx"),
        tokens=str(SENSEVOICE_DIR / "tokens.txt"),
        num_threads=num_threads, use_itn=True, language=language)
    audio = _load_audio_16k(path)
    stream = rec.create_stream()
    stream.accept_waveform(16000, audio.tolist())
    rec.decode_stream(stream)
    r = stream.result
    out = parse_sensevoice_result(r.text, list(r.tokens),
                                  [float(x) for x in r.timestamps])
    out["duration_s"] = round(len(audio) / 16000, 2)
    out["latency_s"] = round(time.time() - t0, 2)
    return out


def _norm_text(t):
    return "".join(ch for ch in t if ch.isalnum())


def consensus_audit(primary, cross):
    """两路 ASR 逐字校对审计。纯函数可测。
    返回分歧清单：全文不一致、零时长词（幻觉字嫌疑）。"""
    issues = []
    for w in cross.get("words", []):
        if w["end"] - w["start"] < 0.03:
            issues.append({"type": "zero_duration_word", "word": w["word"],
                           "start": w["start"],
                           "note": "零时长词疑幻觉字，须逐字校对"})
    a = _norm_text("".join(s["text"] for s in primary.get("segments", [])))
    b = _norm_text("".join(s["text"] for s in cross.get("segments", [])))
    if a != b:
        issues.append({"type": "text_disagreement",
                       "primary_text": a, "cross_text": b,
                       "note": "两路文本不一致，须结合上下文逐字校对后定字幕"})
    return {"agree": not issues, "issues": issues}



def transcribe(path, model_size="small", language="zh", prompt=None,
               backend=None, cpu_lock_path=None,
               sensevoice_num_threads=None, whisper_cpu_threads=None,
               whisper_num_workers=None):
    """统一入口：backend=consensus/sensevoice/groq/local，None 读 config。
    consensus=SenseVoice 主识别 + Groq 交叉核对审计；任一路失败回退不断链。
    锁只在本地 ASR 入口内部取得：consensus 的 Groq 网络等待、groq
    后端本身都不占 CPU 重任务锁；groq 失败回退本地时才拿锁。"""
    backend = backend or _config_backend()
    if backend == "sensevoice":
        return transcribe_sensevoice(
            path, language=language, num_threads=sensevoice_num_threads,
            cpu_lock_path=cpu_lock_path)
    if backend == "consensus":
        primary = transcribe_sensevoice(
            path, language=language, num_threads=sensevoice_num_threads,
            cpu_lock_path=cpu_lock_path)
        try:
            cross = transcribe_groq(path, language=language, prompt=prompt)
        except Exception as exc:
            primary["audit"] = {"agree": None,
                                "issues": [{"type": "cross_check_failed",
                                            "note": type(exc).__name__}]}
            return primary
        primary["backend"] = "consensus"
        primary["cross_check"] = {"backend": cross["backend"],
                                  "model": cross["model"],
                                  "segments": cross["segments"]}
        primary["audit"] = consensus_audit(primary, cross)
        return primary
    if backend == "groq":
        try:
            return transcribe_groq(path, language=language, prompt=prompt)
        except Exception as exc:  # 额度/网络/限流：回退本地不断链，记录原因
            result = _transcribe_local(
                path, model_size, language, prompt,
                cpu_threads=whisper_cpu_threads,
                num_workers=whisper_num_workers,
                cpu_lock_path=cpu_lock_path)
            result["fallback_from"] = f"groq: {type(exc).__name__}"
            return result
    return _transcribe_local(
        path, model_size, language, prompt,
        cpu_threads=whisper_cpu_threads, num_workers=whisper_num_workers,
        cpu_lock_path=cpu_lock_path)


def _transcribe_local(path, model_size="small", language="zh", prompt=None,
                      cpu_threads=None, num_workers=None,
                      cpu_lock_path=None):
    """本地 faster-whisper。Return segments+words。Downloads model on first use。
    CPU 重任务：持跨进程锁（同进程已持锁时计数重入）。"""
    from runtime.resource_lock import cpu_heavy_lock
    with cpu_heavy_lock(cpu_lock_path):
        return _transcribe_local_locked(
            path, model_size, language, prompt,
            cpu_threads=cpu_threads, num_workers=num_workers)


def _transcribe_local_locked(path, model_size="small", language="zh",
                             prompt=None, cpu_threads=None,
                             num_workers=None):
    settings = _resolve_thread_settings(_load_config())
    cpu_threads = _positive_int(
        cpu_threads, settings["whisper_cpu_threads"]) \
        if cpu_threads is not None else settings["whisper_cpu_threads"]
    num_workers = _positive_int(
        num_workers, settings["whisper_num_workers"]) \
        if num_workers is not None else settings["whisper_num_workers"]
    os.environ.setdefault("HF_HOME", str(MODEL_DIR))
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")  # xet 通道在本机超时
    from faster_whisper import WhisperModel
    model = WhisperModel(model_size, device="cpu", compute_type="int8",
                         cpu_threads=cpu_threads, num_workers=num_workers,
                         download_root=str(MODEL_DIR))
    t0 = time.time()
    segments, info = model.transcribe(
        _load_audio_16k(path), language=language, vad_filter=True,
        initial_prompt=prompt, condition_on_previous_text=False,
        word_timestamps=True,
        vad_parameters={"min_silence_duration_ms": 500})
    out, words = [], []
    for s in segments:
        if not s.text.strip():
            continue
        out.append({"start": round(float(s.start), 2), "end": round(float(s.end), 2),
                    "text": s.text.strip()})
        for w in (s.words or []):
            if w.word.strip():
                words.append({"start": round(float(w.start), 2),
                              "end": round(float(w.end), 2),
                              "word": w.word.strip()})
    return {"segments": out, "words": words, "language": info.language,
            "duration_s": round(info.duration, 2), "model": model_size,
            "backend": "local", "latency_s": round(time.time() - t0, 2)}


def _load_audio_16k(path):
    """ffmpeg 提 16k 单声道 wav -> float32 numpy。
    不走 faster-whisper 内置 PyAV 解码（本机 PyAV 版本不兼容）。"""
    import subprocess
    import tempfile
    import wave

    import numpy as np
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
        wav_path = tf.name
    try:
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-i", str(path),
             "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", wav_path],
            check=True, capture_output=True, timeout=300)
        with wave.open(wav_path) as w:
            frames = w.readframes(w.getnframes())
        return np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    finally:
        Path(wav_path).unlink(missing_ok=True)


_PUNCH = ("！", "？", "!", "?", "哈哈", "笑", "真的", "我跟你说", "记住")


def _window_score(segs):
    chars = sum(len(s["text"]) for s in segs)
    punch = sum(6 for s in segs for k in _PUNCH if k in s["text"])
    gaps = sum(max(0.0, segs[i + 1]["start"] - segs[i]["end"])
               for i in range(len(segs) - 1))
    return chars + punch - gaps * 8


def select_highlight(segments, min_s=30, max_s=60):
    """Pick the best [start, end] window within [min_s, max_s] seconds.

    Windows align to segment boundaries (sentence selection, not mid-word
    cuts). Returns dict or None when speech is too sparse to fill min_s.
    """
    segs = [s for s in segments if s["text"]]
    best = None
    for i, first in enumerate(segs):
        window = []
        for s in segs[i:]:
            if s["end"] - first["start"] > max_s:
                break
            window.append(s)
            dur = s["end"] - first["start"]
            if dur >= min_s:
                score = _window_score(window)
                if best is None or score > best["score"]:
                    best = {"start_s": first["start"], "end_s": s["end"],
                            "duration_s": round(dur, 2),
                            "score": round(score, 2),
                            "lines": [dict(x) for x in window]}
    return best


def save_transcript(result, out_path):
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                   encoding="utf-8")
    return str(out)
