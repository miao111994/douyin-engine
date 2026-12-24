"""BGM 适配确认门：选曲前先确认曲子配不配画面内容，再谈抖音曲库选哪首。

办法（GitHub 检索定版，2026-12-21）：
- LAION-AI/CLAP（2,386 星，+34/30天，CC0）：文本-音频同一嵌入空间，
  画面/台词内容转英文语义提示，与候选曲音频算余弦，语义适配可量化。
  本地跑 ONNX int8 版（larger_clap_general，音频塔 79MB+文本塔 141MB），
  免 torch，CPU 可跑；与 fp32 余弦 0.998。
- librosa（10,292 星，+1,232/30天猛增）：节拍 BPM、能量弧、高光峰对齐、
  人声频段占比（歌词抢频惩罚）。
- 否决：facebookresearch/ImageBind（9,091 星，+4/12天近停滞，CC-BY-NC
  非商用、huge 权重数 GB）；openai/CLIP（34,741 星，+108/30天）只有
  图文空间，与 CLAP 音频空间不对齐，桥接投影（antflydb/clipclap）用
  AudioCaps 环境声训练，音乐梗语义不可靠，只借思路不整装。

门逻辑：语义分（正提示均值-负提示均值）为硬关，节拍/能量弧/抢频为
排序分。语义不过门直接淘汰，不许靠能量弧凑分选曲。
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import dataclass, field

MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", ".models", "clap-onnx-int8")
BEAT_DIR = os.path.join(os.path.dirname(__file__), "..", ".models", "beat-this-onnx")
AUDIO_ONNX = "larger-clap-general-audio.onnx"   # 输入 [W,320000] 32kHz 10s
TEXT_ONNX = "larger-clap-general-text.onnx"     # 输入 input_ids [T,L]<=77
TOKENIZER = "tokenizer.json"
SR = 32000
WIN = 320000

# 语义硬关阈值（alt 实测标定，见 hidden_files/bgm-fit-gate/）
# 默认语义层是 CLAP2（margin 门 0.08）；旧 CLAP 兜底门 0.02。
# 显示/报告阈值必须按实际模型走，禁止再把 0.02 当默认口径误导。
SEMANTIC_MARGIN_MIN = 0.02   # 旧 CLAP 兜底：正-负提示余弦差下限
CLAP2_MARGIN_MIN = 0.08      # 默认 CLAP2 语义门
DEFAULT_MARGIN_MIN = CLAP2_MARGIN_MIN
SEMANTIC_POS_MIN = 0.10      # 正提示均值下限

# 分模板 margin 阈值校准（2026-12-24 E轨实测，CLAP2 场景提示）：
# 样本=本地 BGM 池 9 首有标签原创 loop（hidden_files/bgm-pool{,2}，
# 浪漫4/幽默3/反差1/口播1）× 4 模板，margin 取滑窗最大值。
# 对标库 56 条只有曲名文本、无音频文件，无法打分，不作校准样本。
# - humor_contrast：正例 0.041/0.046/0.050，负例最高 0.013，
#   分离干净；统一门 0.08 会把正例全拒。校准为 0.03
#   （正例 3/3 过、负例 0/6 过）。
# - romance：正例 0.068-0.086，负例 contrast-dark 0.081/spoken
#   0.066 与正例重叠，无阈值可分离 -> 不硬校准，保持 0.08
#   （正例 1/4、负例 1/5 过），待真实曲目样本再校。
# - sassy_teasing / stage_game：池内无正例样本 -> 不校准，保持
#   0.08。旁证 stage_game 历史实测最高 margin 0.035（蜜桃），
#   0.08 对该模板疑似不可达，但无正例不猜阈值。
TEMPLATE_MARGIN_MIN = {"humor_contrast": 0.03}
TEMPLATE_CALIBRATION = {
    "humor_contrast": {"pos_n": 3, "neg_n": 6, "pos_margin": [0.041, 0.050],
                       "neg_margin_max": 0.013, "threshold": 0.03,
                       "pos_pass": "3/3", "neg_pass": "0/6"},
    "romance": {"pos_n": 4, "neg_n": 5, "pos_margin": [0.068, 0.086],
                "neg_margin_max": 0.081, "threshold": None,
                "note": "正负重叠不硬校准，保持0.08"},
    "sassy_teasing": {"pos_n": 0, "neg_n": 9, "threshold": None,
                      "note": "无正例样本不校准"},
    "stage_game": {"pos_n": 0, "neg_n": 9, "threshold": None,
                   "note": "无正例样本不校准；历史最高margin 0.035"},
}


def margin_min_for(profile, clap=None):
    """实际 margin 门：模板校准值优先，否则模型默认（CLAP2 0.08）。"""
    template = getattr(profile, "template", None)
    if template in TEMPLATE_MARGIN_MIN:
        return TEMPLATE_MARGIN_MIN[template]
    return getattr(clap, "margin_min", DEFAULT_MARGIN_MIN)

# CLAP 嵌入磁盘缓存：同曲同模型滑窗嵌入只算一次（单曲滑窗约 98s）。
# 键含文件 size+mtime，文件变了自动失效；损坏缓存当未命中重算。
CACHE_DIR = os.environ.get(
    "BGM_CLAP_CACHE_DIR",
    os.path.join(os.path.dirname(__file__), "..", "data", "clap_cache"))


def _cache_file(kind, key):
    raw = json.dumps(key, sort_keys=True, ensure_ascii=False).encode()
    digest = hashlib.sha256(raw).hexdigest()
    return os.path.join(CACHE_DIR, f"{kind}-{digest}.npz")


def _cache_load(kind, key):
    try:
        import numpy as np
        with np.load(_cache_file(kind, key)) as z:
            return {k: z[k] for k in z.files}
    except Exception:
        return None


def _cache_save(kind, key, arrays):
    try:
        import numpy as np
        os.makedirs(CACHE_DIR, exist_ok=True)
        path = _cache_file(kind, key)
        tmp = path + f".tmp{os.getpid()}"
        np.savez_compressed(tmp, **arrays)
        os.replace(tmp + ".npz" if not tmp.endswith(".npz") else tmp, path)
    except Exception:
        pass  # 缓存写失败不阻塞选曲


def _file_key(path):
    st = os.stat(path)
    return {"path": os.path.abspath(path), "size": st.st_size,
            "mtime_ns": st.st_mtime_ns}


@dataclass
class ContentProfile:
    """画面内容画像：抽帧目检描述 + 台词转写，归纳成英文语义提示。

    CLAP 文本塔是英文 RoBERTa，中文提示效果差，必须英文；中文梗先翻成
    情绪/态度描述（如傲娇=tsundere, sassy, cheeky, playful teasing）。
    """
    scene_en: str
    transcript_en: str
    emotion_en: list
    positive_prompts: list
    negative_prompts: list
    highlight_sec: float = 10.0
    duration_sec: float = 18.5
    bpm_range: tuple = (0.0, 999.0)  # 内容节奏要求，如幽默反差 (110,150)
    template: str = None  # 画像模板名，分模板阈值校准用


# 画像模板：弱画像（提示词空/泛）是语义门全挂主因。模板给齐
# emotion/正负提示/BPM 区间，调用方只填 scene/transcript/高光秒。
# 人声密集型默认无 BGM 纯人声（2026-12-23 定版）：voice_dense 模板
# 只作标记，preflight 见 no_bgm 直接跳过语义门，不跑 CLAP。
PROFILE_TEMPLATES = {
    "humor_contrast": {
        "emotion_en": ["playful", "comedic", "cheeky", "lighthearted"],
        "positive_prompts": ["funny comedic meme music with a bouncy beat",
                             "playful humorous background music, no sad mood"],
        "negative_prompts": ["romantic piano ballad", "sad emotional song",
                             "epic cinematic trailer music"],
        "bpm_range": (110.0, 150.0)},
    "sassy_teasing": {
        "emotion_en": ["sassy", "tsundere", "cheeky", "playful teasing",
                       "flirty"],
        "positive_prompts": ["sassy flirty pop music with attitude",
                             "cheeky playful teasing background music"],
        "negative_prompts": ["romantic piano ballad", "sad breakup song",
                             "serious documentary music"],
        "bpm_range": (100.0, 150.0)},
    "romance": {
        "emotion_en": ["romantic", "tender", "warm", "dreamy"],
        "positive_prompts": ["romantic tender piano music",
                             "warm dreamy love theme, soft and sweet"],
        "negative_prompts": ["funny comedic meme music",
                             "aggressive electronic dance music",
                             "horror suspense music"],
        "bpm_range": (60.0, 110.0)},
    "stage_game": {
        "emotion_en": ["energetic", "funny", "lively", "celebratory"],
        "positive_prompts": ["energetic variety show game music",
                             "lively comedic stage background music"],
        "negative_prompts": ["romantic piano ballad", "sad emotional song",
                             "calm ambient meditation music"],
        "bpm_range": (110.0, 160.0)},
    "voice_dense_no_bgm": {"no_bgm": True, "emotion_en": [],
                           "positive_prompts": [], "negative_prompts": [],
                           "bpm_range": (0.0, 999.0)},
}


def make_profile(template="humor_contrast", scene_en="", transcript_en="",
                 highlight_sec=10.0, duration_sec=18.5, **overrides):
    """模板 + 场景填空 -> ContentProfile；显式 overrides 覆盖模板默认。"""
    if template not in PROFILE_TEMPLATES:
        raise ValueError(
            f"未知画像模板 {template!r}，可选 {sorted(PROFILE_TEMPLATES)}")
    base = {k: (list(v) if isinstance(v, list) else v)
            for k, v in PROFILE_TEMPLATES[template].items()
            if k != "no_bgm"}
    base.update(scene_en=scene_en, transcript_en=transcript_en,
                highlight_sec=highlight_sec, duration_sec=duration_sec,
                template=template)
    base.update({k: v for k, v in overrides.items() if v is not None})
    if isinstance(base.get("bpm_range"), (list, tuple)):
        base["bpm_range"] = tuple(base["bpm_range"])
    return ContentProfile(**base)


def profile_from_dict(raw):
    """dict 画像 -> ContentProfile：带 template 先套模板再覆盖显式字段，
    旧式全字段 dict 原样兼容。"""
    raw = dict(raw or {})
    template = raw.pop("template", None)
    raw.pop("no_bgm", None)
    if template:
        scene = raw.pop("scene_en", "")
        transcript = raw.pop("transcript_en", "")
        highlight = raw.pop("highlight_sec", 10.0)
        duration = raw.pop("duration_sec", 18.5)
        return make_profile(template, scene, transcript, highlight,
                            duration, **raw)
    raw.setdefault("scene_en", "")
    raw.setdefault("transcript_en", "")
    raw.setdefault("emotion_en", [])
    raw.setdefault("positive_prompts", [])
    raw.setdefault("negative_prompts", [])
    if isinstance(raw.get("bpm_range"), (list, tuple)):
        raw["bpm_range"] = tuple(raw["bpm_range"])
    return ContentProfile(**raw)


@dataclass
class TrackScore:
    name: str
    path: str
    semantic_pos: float = 0.0
    semantic_neg: float = 0.0
    semantic_margin: float = 0.0
    best_window_sec: float = 0.0
    segment_start_sec: float = 0.0
    loops_needed: int = 0
    downbeat_dist_sec: float = 0.0
    bpm: float = 0.0
    arc_corr: float = 0.0
    peak_sec_in_clip: float = 0.0
    vocal_band_ratio: float = 0.0
    gate_pass: bool = False
    margin_min: float = DEFAULT_MARGIN_MIN
    pos_min: float = SEMANTIC_POS_MIN
    cache_hit: bool = False
    rank_score: float = 0.0
    reasons: list = field(default_factory=list)


def _ort_opts():
    """关 CPU arena 防多模型串行时内存只涨不落（CLAP2+beat_this 实测峰值 2.1GB）。"""
    import onnxruntime as ort
    o = ort.SessionOptions()
    o.enable_cpu_mem_arena = False
    o.enable_mem_pattern = False
    return o


class ClapOnnx:
    margin_min = SEMANTIC_MARGIN_MIN
    pos_min = SEMANTIC_POS_MIN
    model_tag = "clap1"

    def __init__(self, model_dir=MODEL_DIR):
        import onnxruntime as ort
        from tokenizers import Tokenizer
        self.audio_sess = ort.InferenceSession(
            os.path.join(model_dir, AUDIO_ONNX), providers=["CPUExecutionProvider"], sess_options=_ort_opts())
        self.text_sess = ort.InferenceSession(
            os.path.join(model_dir, TEXT_ONNX), providers=["CPUExecutionProvider"], sess_options=_ort_opts())
        self.tok = Tokenizer.from_file(os.path.join(model_dir, TOKENIZER))

    def text_embed(self, texts):
        import numpy as np
        key = {"model": self.model_tag, "texts": list(texts)}
        hit = _cache_load("text", key)
        if hit is not None:
            return hit["emb"]
        encs = [self.tok.encode(t) for t in texts]
        maxlen = min(77, max(len(e.ids) for e in encs))
        ids = np.zeros((len(texts), maxlen), dtype=np.int64)
        mask = np.zeros((len(texts), maxlen), dtype=np.int64)
        for i, e in enumerate(encs):
            n = min(len(e.ids), maxlen)
            ids[i, :n] = e.ids[:n]
            mask[i, :n] = 1
        feed = {"input_ids": ids}
        if any(i.name == "attention_mask" for i in self.text_sess.get_inputs()):
            feed["attention_mask"] = mask
        out = self.text_sess.run(None, feed)[0]
        emb = out / np.linalg.norm(out, axis=1, keepdims=True)
        _cache_save("text", key, {"emb": emb})
        return emb

    def audio_embed_windows(self, path, step_sec=2.0):
        """10s 窗滑窗嵌入，返回 (窗起点秒列表, 归一化嵌入矩阵)。"""
        import librosa
        import numpy as np
        key = {"model": self.model_tag, "step": step_sec,
               "file": _file_key(path)}
        hit = _cache_load("audio", key)
        if hit is not None:
            self.last_cache_hit = True
            return hit["starts"].tolist(), hit["emb"]
        self.last_cache_hit = False
        y, _ = librosa.load(path, sr=SR, mono=True)
        if len(y) == 0:
            raise ValueError(f"empty audio: {path}")
        peak = float(np.max(np.abs(y))) or 1.0
        y = y / peak
        starts, windows = [], []
        step = int(step_sec * SR)
        if len(y) <= WIN:
            starts, windows = [0.0], [np.pad(y, (0, WIN - len(y)))]
        else:
            for s in range(0, len(y) - WIN + 1, step):
                starts.append(s / SR)
                windows.append(y[s:s + WIN])
        parts=[]
        for i in range(0, len(windows), 8):  # 分批防 OOM（长曲滑窗）
            parts.append(self.audio_sess.run(None, {"samples": np.stack(windows[i:i+8]).astype("float32")})[0])
        emb = np.concatenate(parts, axis=0)
        emb = emb / np.linalg.norm(emb, axis=1, keepdims=True)
        _cache_save("audio", key,
                    {"starts": np.array(starts), "emb": emb})
        return starts, emb


_BEAT_CACHE = {}


def beat_this_downbeats(path):
    """CPJKU/beat_this small0 ONNX（MIT，10MB+logmel 4MB，免 torch）真强拍。

    返回 (beats_sec, downbeats_sec, bpm)；模型缺失/失败返回 None 走旧路。
    2026-12-21 实测：甩脸色 downbeat 间隔中位 1.88s=4 拍、BPM 130.4
    （librosa 129.2）；Every Hour 96.8（librosa 95.7）；omg 69.8 为半速，
    节奏门按 octave 候选判定。分块 1500 帧(30s)+250 帧重叠防块边界漏拍。
    """
    if path in _BEAT_CACHE:
        return _BEAT_CACHE[path]
    # 磁盘缓存：同曲强拍只算一次（与 CLAP 嵌入同目录）
    try:
        dkey = {"model": "beat_this", "file": _file_key(path)}
        hit = _cache_load("beat", dkey)
        if hit is not None:
            result = (hit["beats"], hit["downs"], float(hit["bpm"][0]))
            _BEAT_CACHE[path] = result
            return result
    except Exception:
        dkey = None
    result = None
    try:
        import librosa
        import numpy as np
        import onnxruntime as ort
        y, _ = librosa.load(path, sr=22050, mono=True)
        mel_s = ort.InferenceSession(os.path.join(BEAT_DIR, "logmel.onnx"),
                                     providers=["CPUExecutionProvider"], sess_options=_ort_opts())
        mel = mel_s.run(None, {"audio": y[None].astype("float32")})[0]
        del mel_s
        sess = ort.InferenceSession(os.path.join(BEAT_DIR, "beat_this_small0.onnx"),
                                    providers=["CPUExecutionProvider"], sess_options=_ort_opts())
        bl = np.full(mel.shape[0], -9.0)
        dl = np.full(mel.shape[0], -9.0)
        CH, OV = 1500, 250
        for st in range(0, mel.shape[0], CH - OV):
            seg = mel[st:st + CH]
            o = sess.run(None, {"mel": seg[None].astype("float32")})
            lo = 0 if st == 0 else OV // 2
            hi = len(seg) if st + CH >= mel.shape[0] else len(seg) - OV // 2
            bl[st + lo:st + hi] = o[0][0][lo:hi]
            dl[st + lo:st + hi] = o[1][0][lo:hi]
            if st + CH >= mel.shape[0]:
                break
        del sess

        def pick(logits):
            p = 1 / (1 + np.exp(-logits))
            idx = [i for i in range(1, len(p) - 1)
                   if p[i] > 0.5 and p[i] >= p[i - 1] and p[i] >= p[i + 1]]
            sel = []
            for i in idx:
                if sel and i - sel[-1] < 5:
                    if p[i] > p[sel[-1]]:
                        sel[-1] = i
                else:
                    sel.append(i)
            return np.array(sel) / 50.0

        beats, downs = pick(bl), pick(dl)
        bpm = float(60 / np.median(np.diff(beats))) if len(beats) > 2 else 0.0
        result = (beats, downs, bpm)
    except Exception:
        result = None
    if result is not None and dkey is not None:
        import numpy as np
        _cache_save("beat", dkey, {"beats": np.asarray(result[0]),
                                   "downs": np.asarray(result[1]),
                                   "bpm": np.array([result[2]])})
    _BEAT_CACHE[path] = result
    return result


CLAP2_DIR = os.path.join(os.path.dirname(__file__), "..", ".models", "clap2-medium-onnx")


class Clap2Onnx:
    """LAION CLAP2-M 社区 ONNX（Apache-2.0，595MB，免 torch）。

    2026-12-21 alt 6 候选同集验证：通用提示词下浪漫错位对照 margin 排第 1
    （不如旧 CLAP）；场景化提示（scene_en+emotion_en 自动构造）下用户已否的
    《甩脸色》margin 0.060 垫底、错位对照 0.069 次底、其余候选 ≥0.100，
    分离优于旧 CLAP 任何提示集（旧版已否曲始终居首）。故默认语义层换
    CLAP2+场景提示，margin 门 0.08；旧 CLAP 保留兜底。单曲 161s 滑窗约
    98s、RSS 约 700MB，长曲候选先粗筛再进门。
    """
    margin_min = CLAP2_MARGIN_MIN
    pos_min = 0.10
    model_tag = "clap2"

    def __init__(self, model_dir=CLAP2_DIR):
        import onnxruntime as ort
        from tokenizers import Tokenizer
        self._ort = ort
        self.model_dir = model_dir
        self.tok = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))
        self.tok.enable_truncation(256)
        self.tok.enable_padding(length=256, pad_id=50258)
        self._text_sess = None
        self._audio_sess = None
        self._text_cache = {}

    def prompts_for(self, profile):
        pos = [f"Music that fits this scene: {profile.scene_en}.",
               f"This music feels {', '.join(profile.emotion_en)}."]
        neg = [p if p.startswith("This") else f"This is {p}."
               for p in profile.negative_prompts]
        return pos, neg

    def text_embed(self, texts):
        import numpy as np
        key = tuple(texts)
        if key in self._text_cache:
            return self._text_cache[key]
        dkey = {"model": self.model_tag, "texts": list(texts)}
        hit = _cache_load("text", dkey)
        if hit is not None:
            self._text_cache[key] = hit["emb"]
            return hit["emb"]
        if self._text_sess is None:
            self._text_sess = self._ort.InferenceSession(
                os.path.join(self.model_dir, "text_model.onnx"),
                providers=["CPUExecutionProvider"], sess_options=_ort_opts())
        ids = np.array([self.tok.encode(t).ids for t in texts], dtype=np.int64)
        out = np.concatenate([self._text_sess.run(None, {"input_ids": ids[i:i + 1]})[0]
                              for i in range(len(texts))])
        emb = out / np.linalg.norm(out, axis=1, keepdims=True)
        self._text_cache[key] = emb
        _cache_save("text", dkey, {"emb": emb})
        return emb

    def audio_embed_windows(self, path, step_sec=2.0):
        import librosa
        import numpy as np
        key = {"model": self.model_tag, "step": step_sec,
               "file": _file_key(path)}
        hit = _cache_load("audio", key)
        if hit is not None:
            self.last_cache_hit = True
            return hit["starts"].tolist(), hit["emb"]
        self.last_cache_hit = False
        if self._audio_sess is None:
            self._text_sess = None  # 释放文本塔再载音频塔，控内存
            self._audio_sess = self._ort.InferenceSession(
                os.path.join(self.model_dir, "audio_model.onnx"),
                providers=["CPUExecutionProvider"], sess_options=_ort_opts())
        y, _ = librosa.load(path, sr=SR, mono=True)
        if len(y) == 0:
            raise ValueError(f"empty audio: {path}")
        y = y / (float(np.max(np.abs(y))) or 1.0)
        starts, embs = [], []
        step = int(step_sec * SR)
        windows = [(0.0, y)] if len(y) <= WIN else \
            [(s / SR, y[s:s + WIN]) for s in range(0, len(y) - WIN + 1, step)]
        for st, w in windows:
            e = self._audio_sess.run(None, {"waveform": w[None].astype("float32")})[0][0]
            embs.append(e / np.linalg.norm(e))
            starts.append(st)
        emb = np.stack(embs)
        _cache_save("audio", key,
                    {"starts": np.array(starts), "emb": emb})
        return starts, emb


def _arc_corr(path, profile: ContentProfile, window_start: float):
    """候选段能量弧与内容弧（高光峰）相关 + 峰位置 + 人声频段占比。"""
    import librosa
    import numpy as np
    y, sr = librosa.load(path, sr=22050, mono=True,
                         offset=window_start, duration=profile.duration_sec)
    if len(y) < sr:
        y = np.pad(y, (0, sr - len(y)))
    tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
    bpm = float(np.atleast_1d(tempo)[0])
    per_sec = []
    for i in range(int(profile.duration_sec)):
        seg = y[i * sr:(i + 1) * sr]
        per_sec.append(float(np.sqrt(np.mean(seg ** 2))) if len(seg) else 0.0)
    per_sec = np.array(per_sec)
    content_arc = np.exp(-0.5 * ((np.arange(len(per_sec)) - profile.highlight_sec) / 4.0) ** 2)
    if per_sec.std() < 1e-6:
        arc = 0.0
    else:
        arc = float(np.corrcoef(per_sec, content_arc)[0, 1])
    peak_sec = float(np.argmax(per_sec))
    spec = np.abs(librosa.stft(y))
    freqs = librosa.fft_frequencies(sr=sr)
    vocal = spec[(freqs >= 300) & (freqs <= 3400)].sum()
    vocal_ratio = float(vocal / (spec.sum() + 1e-9))
    return bpm, arc, peak_sec, vocal_ratio


def _segment_windows(path, profile, clap_starts, margins, poss, negs, downbeats=None):
    """全曲滑窗选段：语义窗与选段窗对齐（插值），arc/峰/循环惩罚同窗计算。
    2026-12-21 实测推翻单窗：omg arc -0.215->0.797(30s)，甩脸色 0.281->0.696(95s)。"""
    import librosa
    import numpy as np
    y, sr = librosa.load(path, sr=22050, mono=True)
    dur = len(y)/sr
    need = int(profile.duration_sec)
    loops = 0
    yy = y
    while len(yy) < need*sr:
        yy = np.concatenate([yy, y]); loops += 1
    per_sec = np.array([float(np.sqrt(np.mean(yy[i*sr:(i+1)*sr]**2))) if len(yy[i*sr:(i+1)*sr]) else 0.0
                        for i in range(int(len(yy)/sr))])
    content_arc = np.exp(-0.5*((np.arange(need)-profile.highlight_sec)/4.0)**2)
    best=None
    max_start = max(0, len(per_sec)-need)
    for st in range(max_start+1):
        seg = per_sec[st:st+need]
        arc = float(np.corrcoef(seg, content_arc)[0,1]) if seg.std()>1e-6 else 0.0
        peak = float(np.argmax(seg))
        # semantic interp at segment center window
        center = st + min(5.0, profile.duration_sec/2)
        margin = float(np.interp(center, clap_starts, margins)) if len(clap_starts)>1 else float(margins[0])
        pos = float(np.interp(center, clap_starts, poss)) if len(clap_starts)>1 else float(poss[0])
        neg = float(np.interp(center, clap_starts, negs)) if len(clap_starts)>1 else float(negs[0])
        # 强拍对齐：高光点到最近 downbeat 距离（beat_this 真强拍，循环曲取模）
        db_dist = 0.0
        if downbeats is not None and len(downbeats):
            target = st + profile.highlight_sec
            if loops and dur > 0:
                target = target % dur
            db_dist = float(np.min(np.abs(downbeats - target)))
        score = 2*margin + pos + 0.5*arc - 0.04*abs(peak-profile.highlight_sec) - 0.1*loops - 0.25*db_dist
        cand=(score, float(st), arc, peak, margin, pos, neg, db_dist)
        if best is None or score>best[0]: best=cand
    return best, loops, dur


def score_track(clap: ClapOnnx, profile: ContentProfile, name: str, path: str) -> TrackScore:
    import numpy as np
    if hasattr(clap, "prompts_for"):
        pos_prompts, neg_prompts = clap.prompts_for(profile)
    else:
        pos_prompts, neg_prompts = profile.positive_prompts, profile.negative_prompts
    pos_emb = clap.text_embed(pos_prompts)
    neg_emb = clap.text_embed(neg_prompts)
    starts, audio_emb = clap.audio_embed_windows(path)
    pos = audio_emb @ pos_emb.T
    neg = audio_emb @ neg_emb.T
    margins = pos.mean(axis=1) - neg.mean(axis=1)
    beat_info = beat_this_downbeats(path)
    downs = beat_info[1] if beat_info else None
    best, loops, dur = _segment_windows(path, profile, starts, margins, pos.mean(axis=1), neg.mean(axis=1), downbeats=downs)
    score_seg, seg_start, arc, peak, margin, posv, negv, db_dist = best
    ts = TrackScore(name=name, path=path)
    ts.semantic_pos = round(float(posv), 4)
    ts.semantic_neg = round(float(negv), 4)
    ts.semantic_margin = round(float(margin), 4)
    ts.best_window_sec = round(float(seg_start), 1)
    ts.segment_start_sec = round(float(seg_start), 1)
    ts.loops_needed = int(loops)
    bpm, _arc_old, _peak_old, vocal = _arc_corr(path, profile, seg_start)
    if beat_info and beat_info[2] > 0:
        bpm = beat_info[2]  # beat_this 拍间隔中位，优于 librosa tempogram 量化值
    ts.bpm, ts.arc_corr = round(bpm, 1), round(float(arc), 3)
    ts.peak_sec_in_clip, ts.vocal_band_ratio = peak, round(vocal, 3)
    ts.downbeat_dist_sec = round(float(db_dist), 3)
    # octave 歧义：半速/倍速任一落入区间即过节奏门（如 omg 69.8*2=139.6）
    bpm_ok = any(profile.bpm_range[0] <= b <= profile.bpm_range[1]
                 for b in (bpm, bpm * 2, bpm / 2))
    margin_min = margin_min_for(profile, clap)
    pos_min = getattr(clap, "pos_min", SEMANTIC_POS_MIN)
    ts.margin_min, ts.pos_min = margin_min, pos_min
    ts.cache_hit = bool(getattr(clap, "last_cache_hit", False))
    ts.gate_pass = (ts.semantic_margin >= margin_min
                    and ts.semantic_pos >= pos_min and bpm_ok)
    if ts.semantic_margin < margin_min or ts.semantic_pos < pos_min:
        parts = []
        if ts.semantic_margin < margin_min:
            parts.append(f"margin={ts.semantic_margin}<{margin_min}")
        if ts.semantic_pos < pos_min:
            parts.append(f"pos={ts.semantic_pos}<{pos_min}")
        ts.reasons.append("语义不过门 " + " ".join(parts))
    if not bpm_ok:
        ts.reasons.append(f"节奏不过门 bpm={ts.bpm} 要求{profile.bpm_range}")
    if loops:
        ts.reasons.append(f"短曲需循环{loops}次接缝惩罚")
    peak_bonus = max(0.0, 1.0 - abs(peak - profile.highlight_sec) / max(profile.duration_sec, 1))
    ts.rank_score = round(ts.semantic_margin*2 + ts.semantic_pos + 0.5*arc + 0.2*peak_bonus - 0.3*max(0.0, vocal-0.55) - 0.1*loops - 0.25*db_dist, 4)
    return ts

def rank_candidates(profile: ContentProfile, candidates: dict, clap=None):
    """candidates: {曲名: 音频路径}。返回按 rank_score 降序的 TrackScore 列表，
    语义不过门者排在过门者之后（不许凑分翻盘）。"""
    if clap is None:
        try:
            clap = Clap2Onnx()
        except Exception:
            clap = ClapOnnx()
    scores = [score_track(clap, profile, n, p) for n, p in candidates.items()]
    scores.sort(key=lambda s: (s.gate_pass, s.rank_score), reverse=True)
    return scores


def gate_report(profile: ContentProfile, scores) -> dict:
    return {
        "content": {
            "scene_en": profile.scene_en,
            "transcript_en": profile.transcript_en,
            "emotion_en": profile.emotion_en,
            "positive_prompts": profile.positive_prompts,
            "negative_prompts": profile.negative_prompts,
            "highlight_sec": profile.highlight_sec,
            "duration_sec": profile.duration_sec,
        },
        "thresholds": {
            "margin_min": getattr(scores[0], "margin_min",
                                  DEFAULT_MARGIN_MIN) if scores
            else DEFAULT_MARGIN_MIN,
            "pos_min": getattr(scores[0], "pos_min",
                               SEMANTIC_POS_MIN) if scores
            else SEMANTIC_POS_MIN},
        "tracks": [vars(s) for s in scores],
        "selected": next((s.name for s in scores if s.gate_pass), None),
    }
