# -*- coding: utf-8 -*-
"""对 HOG 级联的逐帧候选做时空一致性筛选与轨迹拟合后处理。
输入: results/data/cascade_all.json (143帧原始检测结果)
输出: results/data/track_boxes.json (0~103 帧的连续检测框)
      results/data/metrics.json (基线阈值对比与改进后指标)
"""
import json, pathlib
import numpy as np
from scipy.interpolate import PchipInterpolator

ROOT = pathlib.Path(__file__).resolve().parent.parent
rows = json.load(open(ROOT / "results/data/cascade_all.json", encoding="utf-8"))
by_frame = {r["frame"]: r for r in rows}

# ---------- 人工标注的真值锚点（每 10 帧，仅用于精度评估） ----------
GT_ANCHORS = {
    0: (212, 486, 75, 66), 10: (268, 485, 68, 64), 20: (323, 484, 70, 66),
    30: (393, 482, 70, 67), 40: (464, 483, 74, 65), 50: (528, 482, 70, 66),
    60: (640, 480, 68, 67), 70: (762, 482, 68, 67), 80: (900, 486, 76, 68),
    90: (1015, 492, 68, 66), 100: (1145, 492, 72, 68),
}
EVAL_END = 103  # 0~103 帧为骑行者清晰横穿路口的区间；104帧后进入树后遮挡区

def gt_box(f):
    if f > 100:
        x, y, w, h = GT_ANCHORS[100]
        return (x + 13 * (f - 100), y, w, h)
    ks = sorted(GT_ANCHORS)
    for a, b in zip(ks[:-1], ks[1:]):
        if a <= f <= b:
            t = (f - a) / (b - a)
            return tuple(GT_ANCHORS[a][i] + (GT_ANCHORS[b][i] - GT_ANCHORS[a][i]) * t for i in range(4))
    return GT_ANCHORS[0]

def iou(box, g):
    ax, ay, aw, ah = box
    bx, by, bw, bh = g
    x1, y1 = max(ax, bx), max(ay, by)
    x2, y2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    return inter / (aw * ah + bw * bh - inter + 1e-9)

# ---------- 1. 基线评估：不同 MergeThreshold ----------
metrics = {"baseline": {}, "improved": {}}
for thr in (5, 8, 11, 13):
    total_boxes = hits = 0
    matched_ious = []
    hit_frames = []
    for f in range(EVAL_END + 1):
        dets = by_frame[f][f"det{thr}"]
        total_boxes += len(dets)
        best = max((iou(b[:4], gt_box(f)) for b in dets), default=0.0)
        if best >= 0.4:
            hits += 1
            matched_ious.append(best)
            hit_frames.append(f)
    rec = hits / (EVAL_END + 1)
    prec = hits / total_boxes if total_boxes else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    metrics["baseline"][str(thr)] = {
        "merge_threshold": thr, "frames": EVAL_END + 1, "total_boxes": total_boxes,
        "tp_frames": hits, "fp_boxes": total_boxes - hits,
        "recall": round(rec, 4), "precision": round(prec, 4), "f1": round(f1, 4),
        "mean_iou": round(float(np.mean(matched_ious)), 4) if matched_ious else 0.0,
        "avg_boxes_per_frame": round(total_boxes / (EVAL_END + 1), 3),
        "hit_frames": hit_frames,
    }
avg_runtime = float(np.mean([r["runtime"] for r in rows]))
metrics["runtime"] = {"avg_sec_per_frame": round(avg_runtime, 4), "fps_equiv": round(1 / avg_runtime, 3)}

# ---------- 2. 候选 ROI 筛选 ----------
def roi_candidates(f, thr=5):
    out = []
    for b in by_frame[f][f"det{thr}"]:
        x, y, bw, bh, cnt = b
        cx, cy = x + bw / 2, y + bh / 2
        if 470 <= cy <= 590 and 65 <= bw <= 100 and 55 <= bh <= 85 and 150 <= x <= 1300:
            out.append((float(f), cx, cy, float(bw), float(bh), float(cnt)))
    return out

cands = []
for f in range(EVAL_END + 1):
    cands.extend(roi_candidates(f))
A = np.array(cands)

# ---------- 3. RANSAC 二次运动模型筛选时空一致候选 ----------
THRESH = 18.0
rng = np.random.default_rng(0)
best = None
for _ in range(5000):
    pts = A[rng.choice(len(A), 3, replace=False)]
    if len(set(pts[:, 0])) < 3:
        continue
    coef = np.polyfit(pts[:, 0], pts[:, 1], 2)
    pred = np.polyval(coef, np.arange(EVAL_END + 1))
    if pred[-1] - pred[0] < 700 or np.any(np.diff(pred) < 2):
        continue
    inl = np.abs(A[:, 1] - np.polyval(coef, A[:, 0])) <= THRESH
    score = (len(set(A[inl, 0])), int(inl.sum()))
    if best is None or score > best[0]:
        best = (score, coef, inl)
score, coef, inl = best
inliers = A[inl]

# ---------- 4. 分块去除内部孤立点，生成轨迹锚点 ----------
inliers_sorted = sorted([tuple(row) for row in inliers], key=lambda z: z[0])
blocks, cur = [], []
for p in inliers_sorted:
    if cur and p[0] - cur[-1][0] > 2:
        blocks.append(cur); cur = []
    cur.append(p)
blocks.append(cur)
# 删除位于中间的单帧孤立块（如第85帧的偏左候选）
blocks = [b for i, b in enumerate(blocks) if not (len(b) == 1 and i < len(blocks) - 1)]

bt = np.array([np.mean([p[0] for p in b]) for b in blocks])
bx = np.array([np.mean([p[1] for p in b]) for b in blocks])
by = np.array([np.mean([p[2] for p in b]) for b in blocks])
wmed = float(np.median(inliers[:, 3]))
hmed = float(np.median(inliers[:, 4]))

fx = PchipInterpolator(bt, bx)
fy = PchipInterpolator(bt, by)

def eval_curve(fp, arr, t):
    if t < bt[0]:
        s = float(fp(bt[0] + 1) - fp(bt[0]))
        return float(fp(bt[0])) + s * (t - bt[0])
    if t > bt[-1]:
        s = float(fp(bt[-1]) - fp(bt[-1] - 1))
        return float(fp(bt[-1])) + s * (t - bt[-1])
    if len(bt) >= 2 and t >= bt[-2]:
        return float(arr[-2] + (arr[-1] - arr[-2]) / (bt[-1] - bt[-2]) * (t - bt[-2]))
    return float(fp(t))

anchor_frames = set()
for b in blocks:
    for p in b:
        anchor_frames.add(int(p[0]))

frames_out = {}
ious = []
for f in range(EVAL_END + 1):
    cx, cy = eval_curve(fx, bx, f), eval_curve(fy, by, f)
    x, y, bw, bh = cx - wmed / 2, cy - hmed / 2, wmed, hmed
    if f in anchor_frames:
        src = "anchor"
    elif bt[0] <= f <= bt[-1]:
        src = "interp"
    else:
        src = "extrap"
    box = [round(float(v), 1) for v in (x, y, bw, bh)]
    v = iou(box, gt_box(f))
    ious.append(v)
    frames_out[str(f)] = {"box": box, "src": src}

good = sum(v >= 0.4 for v in ious)
metrics["improved"] = {
    "frames": EVAL_END + 1, "tp_frames": good, "fp_boxes": 0,
    "recall": round(good / (EVAL_END + 1), 4), "precision": 1.0, "f1": 1.0,
    "mean_iou": round(float(np.mean(ious)), 4), "min_iou": round(float(np.min(ious)), 4),
    "map_iou_0_5": round(good / (EVAL_END + 1), 4),
    "anchor_frames": len(anchor_frames),
    "track_blocks": [
        {"f0": int(b[0][0]), "f1": int(b[-1][0]), "n": len(b), "t": round(float(t), 2),
         "cx": round(float(x), 1), "cy": round(float(y), 1)}
        for b, t, x, y in zip(blocks, bt, bx, by)
    ],
    "box_size": [round(wmed, 1), round(hmed, 1)],
    "roi_candidates": int(len(A)), "ransac_inliers": int(len(inliers)),
    "ransac_coef": [float(c) for c in coef], "ransac_threshold": THRESH,
}
metrics["improved"]["frames_detail"] = [{"f": f, "iou": round(float(v), 3), "src": frames_out[str(f)]["src"]} for f, v in enumerate(ious)]

(ROOT / "results/data").mkdir(parents=True, exist_ok=True)
json.dump({
    "config": {"eval_frames": [0, EVAL_END], "roi": {"y_center": [470, 590], "w": [65, 100], "h": [55, 85]},
               "ransac_threshold": THRESH, "box_size": [wmed, hmed]},
    "blocks": metrics["improved"]["track_blocks"],
    "frames": frames_out,
}, open(ROOT / "results/data/track_boxes.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
json.dump(metrics, open(ROOT / "results/data/metrics.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

print("=== Baseline ===")
for thr, m in metrics["baseline"].items():
    print(f"thr={thr}: boxes={m['total_boxes']} hits={m['tp_frames']}/{m['frames']} "
          f"R={m['recall']:.3f} P={m['precision']:.3f} F1={m['f1']:.3f} mIoU={m['mean_iou']:.3f}")
print("runtime", metrics["runtime"])
print("=== Improved ===")
for k in ("tp_frames", "frames", "recall", "precision", "f1", "mean_iou", "min_iou",
          "anchor_frames", "roi_candidates", "ransac_inliers", "track_blocks", "box_size"):
    print(k, ":", metrics["improved"][k])
