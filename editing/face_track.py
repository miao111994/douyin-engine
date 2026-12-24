"""横屏裁切人脸跟踪（YuNet ONNX，onnxruntime 推理，无 cv2 依赖）。

用途：横屏源裁 9:16 时，裁切窗跟随主主体人脸移动，替代静态 focus_x。
- detect_faces(frame_rgb)：单帧人脸检测，返回像素坐标框列表。
- track_subject(video, start, duration)：采样检测 + 主体选择 + 轨迹平滑，
  返回 follow（单人跟随）/ split（双人持续共存，供上下分屏）轨迹；
  检出率过低返回 None，调用方回退静态 focus_x。
- crop_x_expression(trajectory, src_w, crop_w)：ffmpeg crop 滤镜 x 的
  分段线性表达式（变量 t 为成片时间轴秒，输入 -ss 寻址后从 0 起）。

模型：opencv_zoo face_detection_yunet_2023mar.onnx（约 233KB，固定
640x640 输入，BGR 0-255 无归一化），放 engine/.models/yunet/。
后处理与 OpenCV FaceDetectorYN 一致：score=sqrt(cls*obj)，
cx=(col+bbox0)*stride，w=exp(bbox2)*stride，NMS IoU 0.3。
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

MODEL_PATH = (Path(__file__).resolve().parent.parent
              / ".models" / "yunet" / "face_detection_yunet_2023mar.onnx")
INPUT_SIZE = 640
STRIDES = (8, 16, 32)
DEFAULT_SCORE_THRESHOLD = 0.6   # 实测舞台侧脸峰值约 0.88，0.9 会全漏
DEFAULT_NMS_THRESHOLD = 0.3
SAMPLE_MAX_WIDTH = 640          # 采样帧宽上限（模型输入 640，再大只多解码成本）
# split 运动量门槛：轨迹中心位移 std 合成量 sqrt(var(cx)+var(cy)) 下限。
# 依据：真双人样本 huya_1016523026 弱侧轨迹实测 0.0346；静止海报/大屏脸
# 只有检测抖动（640 采样宽 ±1-3px，std ≲0.005）。0.01 距真双人 3.5 倍、
# 距抖动 2 倍。代价：坐姿极稳的真第二人可能被判 follow（降级单人跟随，
# 好过把海报误判成分屏）。相机平移时海报随背景一起动，此门拦不住。
SPLIT_MIN_MOTION_STD = 0.01
MAX_EXPR_SEGMENTS = 60          # crop 表达式分段上限，防长轨迹表达式爆炸


@dataclass
class FaceBox:
    x: float
    y: float
    w: float
    h: float
    score: float

    @property
    def cx(self) -> float:
        return self.x + self.w / 2.0

    @property
    def cy(self) -> float:
        return self.y + self.h / 2.0

    @property
    def area(self) -> float:
        return self.w * self.h


_session = None


def _get_session(model_path=None):
    global _session
    if _session is None or model_path is not None:
        import onnxruntime as ort
        path = Path(model_path) if model_path else MODEL_PATH
        if not path.exists():
            raise FileNotFoundError(f"YuNet 模型不存在: {path}")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.inter_op_num_threads = 1
        sess = ort.InferenceSession(
            str(path), opts, providers=["CPUExecutionProvider"])
        if model_path is None:
            _session = sess
        return sess
    return _session


def _iou(a: FaceBox, b: FaceBox) -> float:
    x0, y0 = max(a.x, b.x), max(a.y, b.y)
    x1, y1 = min(a.x + a.w, b.x + b.w), min(a.y + a.h, b.y + b.h)
    if x1 <= x0 or y1 <= y0:
        return 0.0
    inter = (x1 - x0) * (y1 - y0)
    return inter / (a.area + b.area - inter)


def _nms(boxes, iou_threshold=DEFAULT_NMS_THRESHOLD):
    kept = []
    for box in sorted(boxes, key=lambda b: -b.score):
        if all(_iou(box, k) <= iou_threshold for k in kept):
            kept.append(box)
    return kept


def _decode(outputs, frame_w, frame_h, score_threshold):
    """outputs: dict name->ndarray（cls_8/obj_8/bbox_8/...）。"""
    boxes = []
    sx = frame_w / INPUT_SIZE
    sy = frame_h / INPUT_SIZE
    for stride in STRIDES:
        cls = outputs[f"cls_{stride}"][0, :, 0].astype(np.float64)
        obj = outputs[f"obj_{stride}"][0, :, 0].astype(np.float64)
        bbox = outputs[f"bbox_{stride}"][0].astype(np.float64)
        score = np.sqrt(np.clip(cls, 0.0, None) * np.clip(obj, 0.0, None))
        fm = INPUT_SIZE // stride
        for i in np.nonzero(score >= score_threshold)[0]:
            row, col = divmod(int(i), fm)
            cx = (col + bbox[i, 0]) * stride
            cy = (row + bbox[i, 1]) * stride
            w = math.exp(bbox[i, 2]) * stride
            h = math.exp(bbox[i, 3]) * stride
            boxes.append(FaceBox(
                x=(cx - w / 2.0) * sx, y=(cy - h / 2.0) * sy,
                w=w * sx, h=h * sy, score=float(score[i])))
    return boxes


def detect_faces(frame_rgb, score_threshold=DEFAULT_SCORE_THRESHOLD,
                 nms_threshold=DEFAULT_NMS_THRESHOLD, session=None):
    """frame_rgb: HxWx3 uint8 RGB ndarray。返回 list[FaceBox]（原帧像素坐标，
    按 score 降序）。"""
    from PIL import Image
    h, w = frame_rgb.shape[:2]
    img = Image.fromarray(frame_rgb).resize(
        (INPUT_SIZE, INPUT_SIZE), Image.BILINEAR)
    bgr = np.asarray(img)[:, :, ::-1].astype(np.float32)  # RGB->BGR, 0-255
    x = np.transpose(bgr, (2, 0, 1))[None]
    sess = session or _get_session()
    names = [o.name for o in sess.get_outputs()]
    outputs = dict(zip(names, sess.run(None, {sess.get_inputs()[0].name: x})))
    return _nms(_decode(outputs, w, h, score_threshold), nms_threshold)


# ---------- 轨迹构建（纯函数，可合成样本测试） ----------

def smooth_moving_average(values, window):
    """居中移动平均，window 为奇数个采样点；边缘用可用点平均。"""
    n = len(values)
    if window <= 1 or n == 0:
        return list(values)
    half = window // 2
    out = []
    for i in range(n):
        seg = values[max(0, i - half):min(n, i + half + 1)]
        out.append(sum(seg) / len(seg))
    return out


def apply_deadzone_ratelimit(times, values, dead_zone=0.01, max_speed=0.25):
    """死区+限速：目标与当前位置差 < dead_zone（源宽比例）则不动；
    移动速度不超过 max_speed（源宽比例/秒）。"""
    if not values:
        return []
    out = [values[0]]
    for i in range(1, len(values)):
        dt = max(times[i] - times[i - 1], 1e-6)
        delta = values[i] - out[-1]
        if abs(delta) < dead_zone:
            out.append(out[-1])
        else:
            step = max(-max_speed * dt, min(max_speed * dt, delta))
            out.append(out[-1] + step)
    return out


def _face_choice_score(face, prev_cx=None):
    centeredness = 1.0 - min(abs(face["cx"] - 0.5) * 2.0, 1.0)
    score = (min(1.0, math.sqrt(face["area"] / 0.02))
             * (0.6 + 0.4 * centeredness))
    if prev_cx is not None:
        score -= 1.0 * abs(face["cx"] - prev_cx)   # 连续性：不轻易换人
    return score


def _choose_series(samples):
    """逐帧选主主体。返回 (chosen, detect_rate)：chosen 每帧 face 或 None。
    切镜后主体位置大跳时连续性惩罚会让位给新镜头的大脸。"""
    chosen = []
    prev_cx = None
    for faces in samples:
        if not faces:
            chosen.append(None)
            continue
        best = max(faces, key=lambda f: _face_choice_score(f, prev_cx))
        chosen.append(best)
        prev_cx = best["cx"]
    rate = sum(1 for c in chosen if c is not None) / max(len(samples), 1)
    return chosen, rate


def _series_trajectory(chosen, sample_fps, clamp_lo, clamp_hi):
    """chosen（face/None 列表）-> 轨迹点。插值补洞、切镜分段平滑、
    死区限速；切镜跳变（>0.25 且新位置持续）不平滑不拉速，直接吸附。"""
    n = len(chosen)
    times = [i / sample_fps for i in range(n)]
    raw = [c["cx"] if c else None for c in chosen]
    conf = [c["score"] if c else 0.0 for c in chosen]
    known = [i for i, v in enumerate(raw) if v is not None]
    vals = []
    for i in range(n):
        if raw[i] is not None:
            vals.append(raw[i])
        elif i < known[0]:
            vals.append(raw[known[0]])
        elif i > known[-1]:
            vals.append(raw[known[-1]])
        else:
            lo = max(k for k in known if k < i)
            hi = min(k for k in known if k > i)
            vals.append(raw[lo] + (raw[hi] - raw[lo]) * (i - lo) / (hi - lo))
    # 切镜点：相邻跳变 >0.25
    cuts = {i for i in range(1, n) if abs(vals[i] - vals[i - 1]) > 0.25}
    window = max(1, int(round(sample_fps)) | 1)   # 约 1 秒窗，奇数
    half = window // 2
    smoothed = []
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        seg = [vals[j] for j in range(lo, hi)
               if not any(lo < c <= j or j < c <= i for c in cuts)
               and not any(i < c <= j for c in cuts)]
        smoothed.append(sum(seg) / len(seg) if seg else vals[i])
    out = [smoothed[0]]
    for i in range(1, n):
        if i in cuts:
            out.append(smoothed[i])               # 切镜吸附
            continue
        dt = max(times[i] - times[i - 1], 1e-6)
        delta = smoothed[i] - out[-1]
        if abs(delta) < 0.01:
            out.append(out[-1])
        else:
            step = max(-0.25 * dt, min(0.25 * dt, delta))
            out.append(out[-1] + step)
    return [{"t": round(times[i], 3),
             "cx": round(min(max(out[i], clamp_lo), clamp_hi), 4),
             "confidence": round(conf[i], 3),
             "hit": raw[i] is not None}
            for i in range(n)]


def _series_motion_std(series):
    """轨迹中心位移 std 合成量 sqrt(var(cx)+var(cy))（比例坐标）。
    静止脸（海报/大屏）只剩检测抖动，真人有持续头身位移。"""
    pts = [c for c in series if c]
    if len(pts) < 2:
        return 0.0
    var = 0.0
    for key in ("cx", "cy"):
        vals = [c[key] for c in pts]
        mean = sum(vals) / len(vals)
        var += sum((v - mean) ** 2 for v in vals) / len(vals)
    return math.sqrt(var)


def _split_series(samples, crop_w_ratio):
    """双人判定与左右轨迹序列。两张大脸持续共存、横向分离超出单窗
    可容纳、且两条轨迹都有最低运动量（防静止海报脸误报）时返回
    (left_chosen, right_chosen, split_rate, (motion_l, motion_r))，
    否则 None。"""
    n = len(samples)
    split_frames = 0
    for faces in samples:
        big = [f for f in faces if f["area"] >= 0.004]
        if len(big) >= 2:
            big.sort(key=lambda f: -f["area"])
            if abs(big[0]["cx"] - big[1]["cx"]) > crop_w_ratio * 0.75:
                split_frames += 1
    if n == 0 or split_frames / n < 0.6:
        return None
    # 按 cx 两聚类（以所有大脸 cx 的 25/75 分位初始化）
    cxs = sorted(f["cx"] for faces in samples for f in faces
                 if f["area"] >= 0.004)
    centers = [cxs[len(cxs) // 4], cxs[3 * len(cxs) // 4]]
    for _ in range(10):
        groups = [[], []]
        for cx in cxs:
            groups[0 if abs(cx - centers[0]) <= abs(cx - centers[1])
                   else 1].append(cx)
        new = [sum(g) / len(g) if g else centers[i]
               for i, g in enumerate(groups)]
        if new == centers:
            break
        centers = new
    if centers[0] > centers[1]:
        centers.reverse()
    series = [[], []]
    for faces in samples:
        big = [f for f in faces if f["area"] >= 0.004]
        for side in (0, 1):
            cand = [f for f in big
                    if abs(f["cx"] - centers[side])
                    <= abs(f["cx"] - centers[1 - side])]
            series[side].append(
                max(cand, key=lambda f: f["area"]) if cand else None)
    rates = [sum(1 for c in s if c) / n for s in series]
    if min(rates) < 0.6:
        return None
    motions = tuple(_series_motion_std(s) for s in series)
    if min(motions) < SPLIT_MIN_MOTION_STD:
        return None            # 一侧静止：海报/大屏脸，不算第二人
    return series[0], series[1], split_frames / n, motions


def build_trajectory(samples, src_w, src_h, sample_fps=3.0,
                     min_detect_rate=0.5):
    """samples: 每采样帧人脸比例坐标列表。返回结果 dict 或 None（回退静态）。

    结果: {mode: follow|split, trajectory, tracks(仅split时两条),
           detect_rate, face_area_ratio, mean_score, sample_fps, n_frames}
    trajectory 每项 {t, cx, confidence, hit}，cx 为 crop 中心源宽比例。
    split 时以 tracks[0]/tracks[1]（左/右）为准做上下分屏，trajectory
    是主主体跟随轨迹，可作不分屏时的回退。
    """
    n = len(samples)
    if n == 0 or src_w <= 0 or src_h <= 0:
        return None
    crop_w_ratio = (src_h * 9.0 / 16.0) / src_w
    if crop_w_ratio >= 0.98:
        return None            # 竖屏/近方图裁切窗≈全宽，跟踪无意义
    clamp_lo = crop_w_ratio / 2.0
    clamp_hi = 1.0 - clamp_lo

    chosen, detect_rate = _choose_series(samples)
    if detect_rate < min_detect_rate:
        return None
    hits = [c for c in chosen if c is not None]
    result = {
        "mode": "follow",
        "trajectory": _series_trajectory(chosen, sample_fps,
                                         clamp_lo, clamp_hi),
        "detect_rate": round(detect_rate, 3),
        "face_area_ratio": round(
            sum(c["area"] for c in hits) / len(hits), 4),
        "mean_score": round(sum(c["score"] for c in hits) / len(hits), 3),
        "sample_fps": sample_fps,
        "n_frames": n,
        "crop_w_ratio": round(crop_w_ratio, 4),
    }
    split = _split_series(samples, crop_w_ratio)
    if split is not None:
        left, right, split_rate, motions = split
        result["mode"] = "split"
        result["tracks"] = [
            _series_trajectory(left, sample_fps, clamp_lo, clamp_hi),
            _series_trajectory(right, sample_fps, clamp_lo, clamp_hi),
        ]
        result["split_rate"] = round(split_rate, 3)
        result["split_motion_std"] = [round(m, 4) for m in motions]
    return result


# ---------- 视频采样 ----------

def _probe(video_path):
    out = subprocess.check_output(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height:format=duration",
         "-of", "json", str(video_path)], text=True)
    data = json.loads(out)
    stream = data["streams"][0]
    return (int(stream["width"]), int(stream["height"]),
            float(data["format"]["duration"]))


def track_subject(video_path, start_s=0.0, duration_s=None, sample_fps=3.0,
                  min_detect_rate=0.5, score_threshold=DEFAULT_SCORE_THRESHOLD):
    """采样检测并构建轨迹。返回 build_trajectory 结果（含 src_w/src_h/
    start_s/duration_s）或 None（回退静态 focus_x）。只读源片，不渲染。"""
    src_w, src_h, src_dur = _probe(video_path)
    if duration_s is None:
        duration_s = max(src_dur - start_s, 0.0)
    scale_w = min(src_w, SAMPLE_MAX_WIDTH)
    scale_h = max(2, int(round(src_h * scale_w / src_w / 2)) * 2)
    # -skip_frame noref：跳过非参考帧（多为 B 帧），采样帧取最近参考帧，
    # 时间偏移 <0.2s 量级，对裁切轨迹无碍，解码耗时约减半（实测）。
    cmd = ["ffmpeg", "-v", "error", "-skip_frame", "noref",
           "-ss", str(start_s),
           "-t", str(duration_s), "-i", str(video_path),
           "-vf", f"fps={sample_fps},scale={scale_w}:{scale_h}"
                  ":flags=fast_bilinear",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    frame_bytes = scale_w * scale_h * 3
    samples = []
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    try:
        while True:
            raw = proc.stdout.read(frame_bytes)
            if len(raw) < frame_bytes:
                break
            frame = np.frombuffer(raw, dtype=np.uint8).reshape(
                scale_h, scale_w, 3)
            faces = detect_faces(frame, score_threshold=score_threshold)
            samples.append([{
                "cx": f.cx / scale_w, "cy": f.cy / scale_h,
                "area": f.area / (scale_w * scale_h), "score": f.score,
            } for f in faces])
    finally:
        proc.stdout.close()
        proc.wait(timeout=30)
    result = build_trajectory(samples, src_w, src_h, sample_fps,
                              min_detect_rate)
    if result is not None:
        result.update({"src_w": src_w, "src_h": src_h,
                       "start_s": start_s, "duration_s": duration_s})
    return result


# ---------- ffmpeg crop 表达式 ----------

def _simplify_points(points, epsilon_px=2.0):
    """Douglas-Peucker 简化：保留点分段线性插值对原始点的最大偏差
    ≤epsilon_px（同段数下偏差远小于贪心去点，实测随机游走 101→40px）。"""
    n = len(points)
    if n <= 2:
        return list(points)
    keep = [False] * n
    keep[0] = keep[-1] = True
    stack = [(0, n - 1)]
    while stack:
        a, b = stack.pop()
        if b <= a + 1:
            continue
        t0, x0 = points[a]
        t1, x1 = points[b]
        worst, wi = -1.0, -1
        for i in range(a + 1, b):
            t, x = points[i]
            interp = (x0 if t1 == t0
                      else x0 + (x1 - x0) * (t - t0) / (t1 - t0))
            dev = abs(x - interp)
            if dev > worst:
                worst, wi = dev, i
        if worst > epsilon_px:
            keep[wi] = True
            stack.append((a, wi))
            stack.append((wi, b))
    return [p for p, k in zip(points, keep) if k]


def _max_deviation(points, kept):
    """简化后分段线性轨迹对原始采样点的最大偏差（px）。"""
    if not points or not kept:
        return 0.0
    worst = 0.0
    j = 0
    for t, x in points:
        while j < len(kept) - 2 and kept[j + 1][0] < t:
            j += 1
        t0, x0 = kept[j]
        if j + 1 < len(kept):
            t1, x1 = kept[j + 1]
            interp = x0 if t1 == t0 else x0 + (x1 - x0) * (t - t0) / (t1 - t0)
        else:
            interp = x0
        worst = max(worst, abs(x - interp))
    return worst


def _cap_points(pts, max_segments):
    """简化到 ≤max_segments 段：先逐步加大 epsilon，仍超限则均匀抽稀。
    返回 (kept, max_deviation_px)。"""
    epsilon = 2.0
    kept = _simplify_points(pts, epsilon)
    if len(kept) - 1 > max_segments:
        lo, hi = epsilon, epsilon * 2.0
        while len(_simplify_points(pts, hi)) - 1 > max_segments and hi < 1e6:
            lo, hi = hi, hi * 2.0
        for _ in range(24):            # 二分找刚好压到 cap 的最小 epsilon
            mid = (lo + hi) / 2.0
            if len(_simplify_points(pts, mid)) - 1 > max_segments:
                lo = mid
            else:
                hi = mid
        kept = _simplify_points(pts, hi)
    if len(kept) - 1 > max_segments:
        idx = sorted({round(i * (len(pts) - 1) / max_segments)
                      for i in range(max_segments + 1)})
        kept = [pts[i] for i in idx]
    return kept, _max_deviation(pts, kept)


def crop_x_expression(trajectory, src_w, crop_w,
                      max_segments=MAX_EXPR_SEGMENTS):
    """trajectory: [{t, cx}...] 或 [(t, cx)...]。返回 crop x 分段线性表达式。

    x(t) = floor(clamp(cx*src_w - crop_w/2, 0, src_w-crop_w)/2)*2，
    向下取偶防 1px 抖动（yuv420 色度对齐）。关键点经 epsilon 简化且
    段数 ≤max_segments（默认 60）：超限加大 epsilon、再超限均匀抽稀，
    轨迹偏差由 _cap_points 报告。表达式含逗号，嵌入 filtergraph 时
    须转义为 \\,（单引号包裹内逗号同样需转义，集成时注意）。
    """
    pts = []
    for item in trajectory:
        if isinstance(item, dict):
            t, cx = item["t"], item["cx"]
        else:
            t, cx = item
        x = min(max(cx * src_w - crop_w / 2.0, 0.0), max(src_w - crop_w, 0.0))
        pts.append((float(t), float(x)))
    if not pts:
        raise ValueError("trajectory 为空")
    pts.sort()
    pts, _dev = _cap_points(pts, max_segments)
    if len(pts) == 1:
        return f"{math.floor(pts[0][1] / 2) * 2:.1f}"
    expr = f"{pts[-1][1]:.1f}"
    for i in range(len(pts) - 2, -1, -1):
        t0, x0 = pts[i]
        t1, x1 = pts[i + 1]
        if t1 <= t0:
            seg = f"{x0:.1f}"
        else:
            seg = f"{x0:.1f}+({x1 - x0:.1f})*(t-{t0:.3f})/{t1 - t0:.3f}"
        expr = f"if(lt(t,{t1:.3f}),{seg},{expr})"
    return f"floor(({expr})/2)*2"


if __name__ == "__main__":
    import time
    video = sys.argv[1]
    start = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0
    dur = float(sys.argv[3]) if len(sys.argv) > 3 else None
    t0 = time.time()
    res = track_subject(video, start, dur)
    elapsed = time.time() - t0
    if res is None:
        print(json.dumps({"result": None, "elapsed_s": round(elapsed, 2)},
                         ensure_ascii=False))
    else:
        cxs = [p["cx"] for p in res["trajectory"]]
        summary = {k: v for k, v in res.items()
                   if k not in ("trajectory", "tracks")}
        summary.update({"elapsed_s": round(elapsed, 2),
                        "cx_min": min(cxs), "cx_max": max(cxs),
                        "cx_first": cxs[0], "cx_last": cxs[-1]})
        print(json.dumps(summary, ensure_ascii=False, indent=2))
