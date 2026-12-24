"""源背景音清除：GTCRN 人声增强 + 二级谱门控 + 句间扩展门。

2026-12-23 用户硬规矩：叠 BGM 前源片背景音（舞台音乐/人群底噪）
必须清除干净只留人声，否则两层音乐杂乱。798 实测（hidden_files/
798-audio-clean.md）：GTCRN 单级句间空档 -13.3dB、人声 -0.6dB；
二级谱门控（alpha=2.0/floor=0.05）把空档再压到 -64dBFS。

本模块只产出清理后人声 WAV（16kHz 单声道，GTCRN 原生口径）；
pipeline 混音时把人声居中升混成立体声、BGM 保持自身立体声，
最终统一 48kHz 立体声输出——清理不许把 BGM 压成单声道，
也不许出现 96kHz 之类异常采样率（v3 教训）。

失败明确报错，不静默回退未清理源音冒充已清理。

线程数（P0-2）：config.json audio_clean.num_threads 可配，缺字段/
非法值回保守默认 2。清理计算持 CPU 重任务跨进程锁（CLI edit 已
持锁时同进程计数重入不死锁）；缓存命中是纯 I/O，不拿锁。
"""
import hashlib
import json
import math
import subprocess
import wave
from pathlib import Path

import numpy as np

MODEL_PATH = Path(__file__).resolve().parent / "models" / "gtcrn_simple.onnx"
ENGINE_DIR = Path(__file__).resolve().parent.parent
SAMPLE_RATE = 16000
OUTPUT_SAMPLE_RATE = 48000
OUTPUT_CHANNELS = 2
GTCRN_DEFAULT_THREADS = 2
# 干湿混合（2026-12-24 E轨，监工纠正后口径）：用户 2026-12-23
# 硬规矩「叠 BGM 前源背景音必须清除干净只留人声」，全程混合
# 与此字面冲突，默认关（mix_ratio=1.0 纯清理，开关可开须显式
# 配置/传参，evidence 留痕）。默认只做笑声段局部保护：笑声
# onsets 附近清理占比降到 40% 保笑声能量（含句间笑声——谱门
# 句间扩展门 0.22 会压扁句间笑声，混合在门后局部补回），
# 其余段落清干净，背景音抑制不低于现行。
DEFAULT_MIX_CLEAN_RATIO = 1.0
LAUGH_CLEAN_RATIO = 0.4
LAUGH_WINDOW_S = 1.2


def _audio_clean_section(cfg):
    """config -> audio_clean 段 dict。cfg 或段非 dict（如误写成
    字符串）一律按缺失处理回默认，不抛 AttributeError 崩渲染。"""
    if cfg is None:
        try:
            cfg = json.loads(
                (ENGINE_DIR / "config.json").read_text(encoding="utf-8"))
        except Exception:
            cfg = {}
    if not isinstance(cfg, dict):
        return {}
    section = cfg.get("audio_clean")
    return section if isinstance(section, dict) else {}


def _resolve_gtcrn_threads(cfg=None):
    """config -> GTCRN 线程数。旧配置缺 audio_clean.num_threads
    或非法值（0/负数/非数字）回保守默认 2，不崩不放开。"""
    value = _audio_clean_section(cfg).get("num_threads")
    if isinstance(value, bool):
        return GTCRN_DEFAULT_THREADS
    try:
        value = int(value)
    except (TypeError, ValueError, OverflowError):
        return GTCRN_DEFAULT_THREADS
    return value if value >= 1 else GTCRN_DEFAULT_THREADS


def _resolve_mix_ratio(cfg=None):
    """config audio_clean.mix_clean_ratio -> 混合比，缺失/非法回默认
    1.0（纯清理，硬规矩）；显式 <1.0 才开全程混合。"""
    value = _audio_clean_section(cfg).get("mix_clean_ratio")
    if isinstance(value, bool) or value is None:
        return DEFAULT_MIX_CLEAN_RATIO
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError):
        return DEFAULT_MIX_CLEAN_RATIO
    # NaN 比较恒 False 落回默认；±inf 越界回默认
    return value if 0.0 <= value <= 1.0 else DEFAULT_MIX_CLEAN_RATIO


def mix_clean_dry(cleaned, raw, clean_ratio=DEFAULT_MIX_CLEAN_RATIO,
                  laugh_onsets=None, laugh_clean_ratio=LAUGH_CLEAN_RATIO,
                  laugh_window_s=LAUGH_WINDOW_S, sample_rate=SAMPLE_RATE):
    """清理人声与原声干湿混合（纯函数可测）。

    clean_ratio 为全程清理占比（默认 1.0 纯清理；<1.0 为显式开启
    全程干湿混合）；
    laugh_onsets=[(t_s,score)|t_s] 附近 [t-0.2, t+window] 清理占比
    平滑降到 laugh_clean_ratio 保笑声能量，边缘 0.15s 余弦过渡防咔哒。
    返回 (mixed, evidence)。"""
    if not 0.0 <= clean_ratio <= 1.0:
        raise ValueError(f"mix clean_ratio 越界: {clean_ratio}")
    if not 0.0 <= laugh_clean_ratio <= 1.0:
        raise ValueError(f"laugh_clean_ratio 越界: {laugh_clean_ratio}")
    # sample_rate/laugh_window_s 非法（<=0/NaN/±inf/非数字）回默认：
    # NaN 窗宽会让保护窗扩到全片，默认纯清理静默变原声混合，
    # 触碰「清干净只留人声」硬规矩，绝不放行。
    if isinstance(sample_rate, bool):
        sample_rate = float(SAMPLE_RATE)
    try:
        sample_rate = float(sample_rate)
    except (TypeError, ValueError, OverflowError):
        sample_rate = float(SAMPLE_RATE)
    if not math.isfinite(sample_rate) or sample_rate <= 0:
        sample_rate = float(SAMPLE_RATE)
    if isinstance(laugh_window_s, bool):
        laugh_window_s = LAUGH_WINDOW_S
    try:
        laugh_window_s = float(laugh_window_s)
    except (TypeError, ValueError, OverflowError):
        laugh_window_s = LAUGH_WINDOW_S
    if not math.isfinite(laugh_window_s) or laugh_window_s < 0:
        laugh_window_s = LAUGH_WINDOW_S
    clean = np.asarray(cleaned, dtype=np.float32)
    dry = np.asarray(raw, dtype=np.float32)
    n = min(len(clean), len(dry))
    clean, dry = clean[:n], dry[:n]
    onsets = []
    if not isinstance(laugh_onsets, (list, tuple)):
        laugh_onsets = []
    for item in laugh_onsets:
        try:
            raw_onset = item[0] if isinstance(item, (list, tuple)) else item
            if isinstance(raw_onset, bool):
                continue
            onset = float(raw_onset)
        except (TypeError, ValueError, IndexError, OverflowError):
            continue
        # NaN onset 会扩窗全片、±inf 会 OverflowError 崩渲染：
        # 非有限一律跳过，evidence 也不记 NaN/inf。
        if math.isfinite(onset):
            onsets.append(onset)
    evidence = {"mix_clean_ratio": clean_ratio,
                "laugh_clean_ratio": laugh_clean_ratio,
                "laugh_window_s": laugh_window_s,
                "laugh_onsets": [round(o, 3) for o in onsets]}
    if n == 0 or (clean_ratio >= 1.0 and not onsets):
        return clean.copy(), evidence
    ratio = np.full(n, clean_ratio, dtype=np.float64)
    if onsets and laugh_clean_ratio < clean_ratio:
        # 笑声局部保护：含句间笑声（谱门 0.22 压扁处门后补回）
        edge = max(1, int(0.15 * sample_rate))
        duration_s = n / sample_rate
        for onset in onsets:
            # 先在秒域钳到 [0, duration] 再乘采样率：极大有限 onset
            # 直接相乘会溢出 inf 崩 int()。
            start = int(min(max(0.0, onset - 0.2), duration_s)
                        * sample_rate)
            end = int(min(max(0.0, onset + laugh_window_s), duration_s)
                      * sample_rate)
            if end <= start:
                continue
            seg = np.full(end - start, laugh_clean_ratio)
            fade = min(edge, (end - start) // 2)
            if fade > 0:
                ramp = 0.5 - 0.5 * np.cos(
                    np.linspace(0, math.pi, fade))
                seg[:fade] = clean_ratio + (laugh_clean_ratio
                                            - clean_ratio) * ramp
                seg[-fade:] = laugh_clean_ratio + (clean_ratio
                                                   - laugh_clean_ratio) * ramp
            ratio[start:end] = np.minimum(ratio[start:end], seg)
    mixed = (ratio * clean + (1.0 - ratio) * dry).astype(np.float32)
    evidence["mix_ratio_min"] = round(float(ratio.min()), 3)
    evidence["mix_ratio_mean"] = round(float(ratio.mean()), 3)
    return mixed, evidence


def _rms_db(samples):
    if len(samples) == 0:
        return None
    rms = float(np.sqrt(np.mean(np.square(samples, dtype=np.float64))))
    return round(20.0 * math.log10(max(rms, 1e-12)), 2)


def normalize_segments(segments, duration_s):
    """字幕/分句 -> 合法 (start,end) 列表（成片相对秒，纯函数可测）。"""
    out = []
    for seg in segments or []:
        try:
            if isinstance(seg, (list, tuple)):
                start_raw, end_raw = seg[0], seg[1]
            else:
                start_raw, end_raw = seg["start"], seg["end"]
            start = max(0.0, float(start_raw))
            end = min(float(duration_s), float(end_raw))
        except (KeyError, IndexError, TypeError, ValueError):
            continue
        if end > start:
            out.append((round(start, 3), round(end, 3)))
    return sorted(out)


def _stft(samples, n_fft=1024, hop=256):
    window = np.hanning(n_fft).astype(np.float32)
    if len(samples) < n_fft:
        samples = np.pad(samples, (0, n_fft - len(samples)))
    frames = 1 + (len(samples) - n_fft) // hop
    idx = np.arange(n_fft)[None, :] + hop * np.arange(frames)[:, None]
    return np.fft.rfft(samples[idx] * window, axis=1), window


def _istft(spec, window, hop=256, length=None):
    n_fft = (spec.shape[1] - 1) * 2
    frames = np.fft.irfft(spec, n=n_fft, axis=1) * window
    total = n_fft + hop * (spec.shape[0] - 1)
    out = np.zeros(total, dtype=np.float64)
    norm = np.zeros(total, dtype=np.float64)
    win_sq = np.square(window, dtype=np.float64)
    for i in range(spec.shape[0]):
        start = i * hop
        out[start:start + n_fft] += frames[i]
        norm[start:start + n_fft] += win_sq
    out /= np.maximum(norm, 1e-10)
    if length is not None:
        out = out[:length] if len(out) >= length else np.pad(
            out, (0, length - len(out)))
    return out.astype(np.float32)


def _smooth(values, width):
    if width <= 1 or len(values) == 0:
        return values
    kernel = np.ones(width, dtype=np.float64) / width
    pad = width // 2
    padded = np.pad(values, ((pad, pad), (0, 0)), mode="edge") \
        if values.ndim == 2 else np.pad(values, pad, mode="edge")
    if values.ndim == 2:
        return np.stack([np.convolve(padded[:, j], kernel, mode="valid")
                         for j in range(values.shape[1])], axis=1)
    return np.convolve(padded, kernel, mode="valid")[:len(values)]


def spectral_gate(samples, sample_rate=SAMPLE_RATE, speech_segments=None,
                  alpha=2.0, floor=0.05, gate_floor=0.22):
    """二级谱门控 + 句间扩展门（纯函数可测）。

    噪声谱取句间空档帧（无字幕时取最低能量 20% 帧）的逐频中位；
    增益 = clip(1 - alpha*N/P, floor, 1)，时频平滑防音乐噪声。
    句间帧再乘扩展门 gate_floor（50ms 平滑，保留笑声轮廓不全切）；
    无字幕时以帧能量 VAD 判句间，响亮帧（笑声）只压到 0.55。
    返回 (cleaned, evidence)。"""
    x = np.asarray(samples, dtype=np.float32)
    if len(x) == 0:
        return x, {"noise_frames": 0, "speech_frames": 0}
    # 两端反射填充一帧再做 STFT：否则 Hann 窗边缘 WOLA 归一化分母
    # 趋近 0，谱增益改动会被放大成爆音（合成信号实测峰值 >700）。
    pad = 1024
    x_padded = np.pad(x, pad, mode="reflect") if len(x) > pad else \
        np.pad(x, pad, mode="edge")
    spec, window = _stft(x_padded)
    power = np.square(np.abs(spec), dtype=np.float64)
    # 时域帧 RMS（谱功率均值尺度随 FFT 长度漂移，VAD 阈值不可靠）
    idx = np.arange(1024)[None, :] + 256 * np.arange(spec.shape[0])[:, None]
    frame_rms = np.sqrt(np.mean(np.square(
        x_padded[np.minimum(idx, len(x_padded) - 1)], dtype=np.float64),
        axis=1))
    hop_s = 256 / sample_rate
    centers = (np.arange(spec.shape[0]) * 256 + 512 - pad) / sample_rate
    segments = normalize_segments(speech_segments, len(x) / sample_rate)
    if segments:
        speech = np.zeros(spec.shape[0], dtype=bool)
        for start, end in segments:
            speech |= (centers >= start - 0.15) & (centers <= end + 0.15)
        noise_mask = ~speech
        # 字幕几乎铺满时空档不足 0.5s，退回最低能量帧估噪声谱
        if noise_mask.sum() < max(8, int(0.5 / hop_s)):
            noise_mask = frame_rms <= np.quantile(frame_rms, 0.2)
    else:
        noise_mask = frame_rms <= np.quantile(frame_rms, 0.2)
        # VAD：能量高于噪声中位 2 倍判语音/笑声，膨胀 0.15s 防切字头尾
        thresh = max(float(np.median(frame_rms[noise_mask])) * 2.0, 1e-6)
        speech = frame_rms > thresh
        expand = max(1, int(round(0.15 / hop_s)))
        speech = np.convolve(speech.astype(float),
                             np.ones(2 * expand + 1), mode="same") > 0
    noise_power = np.median(power[noise_mask], axis=0)
    gain = np.clip(1.0 - alpha * noise_power[None, :] /
                   np.maximum(power, 1e-12), floor, 1.0)
    # 时轴平滑（逐频）+ 频轴平滑，防谱门控音乐噪声
    gain = np.stack([_smooth(gain[:, j], 5)
                     for j in range(gain.shape[1])], axis=1)
    gain = np.stack([_smooth(gain[i, :], 3)
                     for i in range(gain.shape[0])], axis=0)
    gain = np.clip(gain, floor, 1.0)
    # 句间扩展门：字幕外压 gate_floor；无字幕时响亮非语音帧（笑声）
    # 只压到 0.55 保留轮廓。50ms 平滑防咔哒。
    gate = np.where(speech, 1.0, gate_floor)
    if not segments:
        loud = frame_rms > max(float(np.median(frame_rms[noise_mask])) * 4.0,
                               1e-6)
        gate = np.where((~speech) & loud, 0.55, gate)
    gate = _smooth(gate, max(1, int(round(0.05 / hop_s))))
    cleaned = _istft(spec * gain * gate[:, None], window,
                     length=len(x_padded))[pad:pad + len(x)]
    evidence = {
        "alpha": alpha, "floor": floor, "gate_floor": gate_floor,
        "noise_frames": int(noise_mask.sum()),
        "speech_frames": int(speech.sum()),
        "segments_used": len(segments),
        "rms_db_before_gate": _rms_db(x),
        "rms_db_after_gate": _rms_db(cleaned),
    }
    return cleaned, evidence


def gtcrn_denoise(samples, model_path=None, num_threads=None,
                  cpu_lock_path=None):
    """GTCRN 人声增强（sherpa-onnx 本地 CPU，零付费）。
    CPU 重任务：持跨进程锁（clean_source_audio/CLI edit 已持锁时
    同进程计数重入）。num_threads=None 读 config，默认 2。"""
    from runtime.resource_lock import cpu_heavy_lock
    with cpu_heavy_lock(cpu_lock_path):
        return _gtcrn_denoise_locked(samples, model_path=model_path,
                                     num_threads=num_threads)


def _gtcrn_denoise_locked(samples, model_path=None, num_threads=None):
    if num_threads is None:
        num_threads = _resolve_gtcrn_threads()
    else:
        num_threads = _resolve_gtcrn_threads(
            {"audio_clean": {"num_threads": num_threads}})
    model = Path(model_path).expanduser() if model_path else MODEL_PATH
    if not model.exists():
        raise FileNotFoundError(
            f"GTCRN 模型缺失: {model}（源背景音清除默认开，"
            "不静默回退未清理源音；确需关用 --no-audio-clean）")
    try:
        import sherpa_onnx
    except ImportError as exc:
        raise RuntimeError(
            "sherpa-onnx 未安装，无法做源背景音清除；"
            "用 engine/.venv 运行，或显式 --no-audio-clean") from exc
    config = sherpa_onnx.OfflineSpeechDenoiserConfig(
        model=sherpa_onnx.OfflineSpeechDenoiserModelConfig(
            gtcrn=sherpa_onnx.OfflineSpeechDenoiserGtcrnModelConfig(
                model=str(model)),
            num_threads=num_threads, debug=False, provider="cpu"))
    if not config.validate():
        raise RuntimeError(f"GTCRN 配置校验失败: {model}")
    denoiser = sherpa_onnx.OfflineSpeechDenoiser(config)
    out = denoiser.run(np.asarray(samples, dtype=np.float32), SAMPLE_RATE)
    y = np.asarray(out.samples, dtype=np.float32)
    if len(y) < len(samples):
        y = np.pad(y, (0, len(samples) - len(y)))
    return y[:len(samples)]


def extract_source_audio(source, start_s, duration_s):
    """源选段 -> 16kHz 单声道 float32（GTCRN 原生口径）。"""
    cmd = ["ffmpeg", "-v", "error", "-ss", str(start_s),
           "-t", str(duration_s), "-i", str(source), "-vn",
           "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "f32le", "-"]
    proc = subprocess.run(cmd, capture_output=True, timeout=300)
    if proc.returncode != 0 or not proc.stdout:
        raise RuntimeError(
            "源音轨提取失败（源无音轨或不可解码），"
            f"源背景音清除无法执行: {proc.stderr[-400:]!r}")
    samples = np.frombuffer(proc.stdout, dtype=np.float32).copy()
    expected = int(round(duration_s * SAMPLE_RATE))
    if len(samples) < expected:
        samples = np.pad(samples, (0, expected - len(samples)))
    return samples[:expected]


def write_wav(path, samples, sample_rate=SAMPLE_RATE):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.clip(samples, -1.0, 1.0)
    pcm = (pcm * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as fh:
        fh.setnchannels(1)
        fh.setsampwidth(2)
        fh.setframerate(sample_rate)
        fh.writeframes(pcm.tobytes())
    return str(path)


def _cache_key(source, start_s, duration_s, segments, model_path,
               alpha, floor, gate_floor, mix_ratio=None,
               laugh_onsets=None, laugh_protect=True):
    src = Path(source).expanduser()
    stat = src.stat()
    model = Path(model_path).expanduser() if model_path else MODEL_PATH
    mstat = model.stat() if model.exists() else None
    payload = json.dumps({
        "source": str(src.resolve()), "size": stat.st_size,
        "mtime": stat.st_mtime, "start_s": start_s,
        "duration_s": duration_s, "segments": segments,
        "model": str(model), "model_size": mstat.st_size if mstat else None,
        "model_mtime": mstat.st_mtime if mstat else None,
        "alpha": alpha, "floor": floor, "gate_floor": gate_floor,
        "mix_ratio": mix_ratio, "laugh_protect": laugh_protect,
        "laugh_onsets": laugh_onsets,
        "version": 3,
    }, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


def clean_source_audio(source, start_s, duration_s, out_wav=None,
                       speech_segments=None, model_path=None,
                       alpha=2.0, floor=0.05, gate_floor=0.22,
                       cache_dir=None, num_threads=None,
                       cpu_lock_path=None, mix_ratio=None,
                       laugh_onsets=None, laugh_protect=True):
    """清理源选段背景音，只留人声。返回 (wav_path, evidence)。

    evidence 进 meta/QC：enabled/method/模型/参数/前后 RMS/缓存命中。
    cache_dir 给定时按源+选段+字幕+模型+参数缓存，迭代重渲不重算。
    缓存命中纯 I/O 不拿锁；真计算持 CPU 重任务锁，锁内复查缓存
    （等锁期间另一进程可能已算好，不重复算）。锁路径：显式注入 >
    环境/config 统一配置 > cache_dir 同级 locks/（生产 cache 在
    data/audio_clean_cache 时即 data/locks/，测试临时 cache 时锁
    也落临时目录）> 默认 data/locks/。"""
    from runtime.resource_lock import (configured_cpu_lock_path,
                                       cpu_heavy_lock)
    segments = normalize_segments(speech_segments, duration_s)
    if mix_ratio is None:
        mix_ratio = _resolve_mix_ratio()
    if not 0.0 <= mix_ratio <= 1.0:
        raise ValueError(f"mix_ratio 越界: {mix_ratio}")
    cache_wav = cache_meta = None
    if cache_dir:
        key = _cache_key(source, start_s, duration_s, segments, model_path,
                         alpha, floor, gate_floor, mix_ratio=mix_ratio,
                         laugh_onsets=laugh_onsets,
                         laugh_protect=laugh_protect)
        cache_wav = Path(cache_dir) / f"{key}.wav"
        cache_meta = Path(cache_dir) / f"{key}.json"

    def _cache_hit():
        if cache_wav and cache_wav.exists() and cache_meta.exists():
            evidence = json.loads(cache_meta.read_text(encoding="utf-8"))
            evidence["cache_hit"] = True
            if out_wav and Path(out_wav) != cache_wav:
                Path(out_wav).parent.mkdir(parents=True, exist_ok=True)
                Path(out_wav).write_bytes(cache_wav.read_bytes())
                return str(out_wav), evidence
            return str(cache_wav), evidence
        return None

    hit = _cache_hit()
    if hit:
        return hit
    lock_path = cpu_lock_path or configured_cpu_lock_path()
    if lock_path is None and cache_dir:
        lock_path = (Path(cache_dir).expanduser().resolve().parent
                     / "locks" / "cpu-heavy.lock")
    with cpu_heavy_lock(lock_path):
        hit = _cache_hit()
        if hit:
            return hit
        return _clean_source_audio_locked(
            source, start_s, duration_s, out_wav=out_wav,
            segments=segments, model_path=model_path, alpha=alpha,
            floor=floor, gate_floor=gate_floor, cache_wav=cache_wav,
            cache_meta=cache_meta, num_threads=num_threads,
            cpu_lock_path=lock_path, mix_ratio=mix_ratio,
            laugh_onsets=laugh_onsets, laugh_protect=laugh_protect)


def _clean_source_audio_locked(source, start_s, duration_s, out_wav=None,
                               segments=None, model_path=None,
                               alpha=2.0, floor=0.05, gate_floor=0.22,
                               cache_wav=None, cache_meta=None,
                               num_threads=None, cpu_lock_path=None,
                               mix_ratio=DEFAULT_MIX_CLEAN_RATIO,
                               laugh_onsets=None, laugh_protect=True):
    raw = extract_source_audio(source, start_s, duration_s)
    enhanced = gtcrn_denoise(raw, model_path=model_path,
                             num_threads=num_threads,
                             cpu_lock_path=cpu_lock_path)
    cleaned, gate_evidence = spectral_gate(
        enhanced, speech_segments=segments, alpha=alpha, floor=floor,
        gate_floor=gate_floor)
    # 干湿混合 + 笑声保护：笑声 onset 未给且保护开时 YAMNet 自动检
    # （原声上检，清理后笑声已被压）；检测失败明确报错不静默跳过。
    if laugh_protect and laugh_onsets is None:
        try:
            from editing.laughter import laughter_onsets, laughter_series
            laugh_onsets = laughter_onsets(laughter_series(raw))
        except Exception as exc:
            raise RuntimeError(
                f"笑声保护 onset 检测失败: {exc}（不静默跳过；"
                "确需关用 laugh_protect=False）") from exc
    cleaned, mix_evidence = mix_clean_dry(
        cleaned, raw, clean_ratio=mix_ratio,
        laugh_onsets=laugh_onsets if laugh_protect else None)
    mix_evidence["laugh_protect"] = bool(laugh_protect)
    # 防削波：只在峰值超限时整体缩放，不做响度归一（混音链 loudnorm 负责）
    peak = float(np.max(np.abs(cleaned))) if len(cleaned) else 0.0
    peak_scale = 0.99 / peak if peak > 0.99 else 1.0
    if peak_scale < 1.0:
        # 源 float 解码峰值可 >1；整体缩放防削波，混音链 loudnorm
        # 随后 renormalize 人声响度，相对空档抑制量不受影响。
        cleaned = cleaned * peak_scale
    target = Path(out_wav) if out_wav else cache_wav
    if target is None:
        raise ValueError("clean_source_audio 需要 out_wav 或 cache_dir")
    write_wav(target, cleaned)
    if cache_wav and Path(target) != cache_wav:
        cache_wav.parent.mkdir(parents=True, exist_ok=True)
        cache_wav.write_bytes(Path(target).read_bytes())
    evidence = {
        "enabled": True,
        "method": "gtcrn+spectral_gate",
        "model": str(Path(model_path).expanduser() if model_path
                     else MODEL_PATH),
        "sample_rate": SAMPLE_RATE, "channels": 1,
        "output_sample_rate": OUTPUT_SAMPLE_RATE,
        "output_channels": OUTPUT_CHANNELS,
        "rms_db_source": _rms_db(raw),
        "rms_db_gtcrn": _rms_db(enhanced),
        "rms_db_clean": _rms_db(cleaned),
        "peak_before_scale": round(peak, 4),
        "peak_scale": round(peak_scale, 4),
        "gtcrn_num_threads": (
            _resolve_gtcrn_threads() if num_threads is None else
            _resolve_gtcrn_threads(
                {"audio_clean": {"num_threads": num_threads}})),
        "cache_hit": False,
        **gate_evidence,
        **mix_evidence,
    }
    if cache_meta:
        cache_meta.parent.mkdir(parents=True, exist_ok=True)
        cache_meta.write_text(json.dumps(evidence, ensure_ascii=False,
                                         indent=2) + "\n", encoding="utf-8")
    return str(target), evidence
