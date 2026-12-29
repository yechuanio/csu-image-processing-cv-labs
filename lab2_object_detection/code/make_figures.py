# -*- coding: utf-8 -*-
"""生成实验报告所需的全部插图与标注结果视频。"""
import json, pathlib, subprocess, sys
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
import cv2  # OpenCV 4.10，可正常读取 rawvideo AVI

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

SRC = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "bikeDetection"
FIG = ROOT / "results" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
VIDEO = ROOT / "results" / "bike_detection_result.mp4"

rows = json.load(open(ROOT / "results/data/cascade_all.json", encoding="utf-8"))
by_frame = {r["frame"]: r for r in rows}
metrics = json.load(open(ROOT / "results/data/metrics.json", encoding="utf-8"))
track = json.load(open(ROOT / "results/data/track_boxes.json", encoding="utf-8"))

GT_ANCHORS = {
    0: (212, 486, 75, 66), 10: (268, 485, 68, 64), 20: (323, 484, 70, 66),
    30: (393, 482, 70, 67), 40: (464, 483, 74, 65), 50: (528, 482, 70, 66),
    60: (640, 480, 68, 67), 70: (762, 482, 68, 67), 80: (900, 486, 76, 68),
    90: (1015, 492, 68, 66), 100: (1145, 492, 72, 68),
}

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

# 读取帧
cap = cv2.VideoCapture(str(SRC / "intersection.avi"))
frames = []
while True:
    ok, fr = cap.read()
    if not ok:
        break
    frames.append(fr)
cap.release()
print("frames loaded:", len(frames))
assert len(frames) == 143

def bgr2rgb(im):
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)

def draw_box(im, box, color, thickness=2):
    x, y, w, h = [int(round(v)) for v in box]
    cv2.rectangle(im, (x, y), (x + w, y + h), color, thickness)
    return im

# ---------------------------------------------------------------- 图1 场景与目标
fig, axes = plt.subplots(3, 1, figsize=(11.5, 6.0), dpi=180)
sample_f = [15, 55, 95]
x0, x1, y0, y1 = 140, 1310, 430, 615
for ax, f in zip(axes, sample_f):
    im = frames[f][y0:y1, x0:x1].copy()
    draw_box(im, [gt_box(f)[0] - x0, gt_box(f)[1] - y0, gt_box(f)[2], gt_box(f)[3]], (0, 255, 0), 2)
    ax.imshow(bgr2rgb(im))
    ax.set_xlim(0, x1 - x0); ax.set_ylim(y1 - y0, 0)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(f"第 {f} 帧：骑行者横穿路口（绿色框为人工标注真值，框约 {gt_box(f)[2]:.0f}×{gt_box(f)[3]:.0f} 像素）",
                 fontsize=10.5, loc="left")
    for s in ax.spines.values():
        s.set_color("#666666"); s.set_linewidth(0.8)
plt.tight_layout()
plt.savefig(FIG / "fig1_scene_samples.jpg", bbox_inches="tight", facecolor="white")
plt.close(fig)

# ---------------------------------------------------------------- 图2 级联结构
import xml.etree.ElementTree as ET
root_xml = ET.parse(SRC / "lowerFAR.xml").getroot()
casc = [x for x in root_xml if x.tag == "cascade"][0]
stages = [x for x in casc if x.tag == "stages"][0]
weak_counts, stage_thr = [], []
for s in list(stages):
    d = {c.tag: (c.text.strip() if c.text and c.text.strip() else None) for c in s}
    weak_counts.append(int(d["maxWeakCount"]))
    stage_thr.append(float(d["stageThreshold"]))
feat_node = [x for x in casc if x.tag == "featureParams"][0]
win_w = int([x for x in casc if x.tag == "width"][0].text)
win_h = int([x for x in casc if x.tag == "height"][0].text)
stage_num = int([x for x in casc if x.tag == "stageNum"][0].text)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 3.8), dpi=180, gridspec_kw={"width_ratios": [1.15, 1]})
st = np.arange(1, stage_num + 1)
bars = ax1.bar(st, weak_counts, color="#4472C4", width=0.58, zorder=2)
for b, v in zip(bars, weak_counts):
    ax1.text(b.get_x() + b.get_width() / 2, v + 2, str(v), ha="center", va="bottom", fontsize=10)
ax1.set_xticks(st); ax1.set_xticklabels([f"第{i}级" for i in st])
ax1.set_ylim(0, 118); ax1.set_ylabel("弱分类器数量 / 个", fontsize=10.5)
ax1.set_title(f"5 级 GAB 级联的弱分类器数（合计 {sum(weak_counts)} 个）", fontsize=11.5)
ax1.grid(axis="y", ls="--", alpha=0.35, zorder=0)
ax1.spines[["top", "right"]].set_visible(False)

ax2.plot(st, stage_thr, marker="o", color="#D9822B", lw=2.2, ms=7, zorder=3)
for x, y in zip(st, stage_thr):
    ax2.annotate(f"{y:.3f}", (x, y), xytext=(0, -16), textcoords="offset points", ha="center", fontsize=9.5)
ax2.set_xticks(st); ax2.set_xticklabels([f"第{i}级" for i in st])
ax2.set_ylim(-0.80, -0.35); ax2.set_ylabel("阶段阈值 stageThreshold", fontsize=10.5)
ax2.set_title("各级阶段阈值", fontsize=11.5)
ax2.grid(axis="y", ls="--", alpha=0.35)
ax2.spines[["top", "right"]].set_visible(False)

fig.text(0.5, 0.015,
         f"模型规格：featureType = HOG，检测窗口 {win_w}×{win_h} 像素，stageType = BOOST（maxDepth = 1，树桩弱分类器），stageNum = {stage_num}",
         ha="center", fontsize=9.8, color="#333333")
plt.tight_layout(rect=[0, 0.055, 1, 1])
plt.savefig(FIG / "fig2_cascade_structure.png", bbox_inches="tight", facecolor="white")
plt.close(fig)

# ---------------------------------------------------------------- 图3 基线关键帧
base_cases = [(20, "命中"), (40, "命中"), (60, "命中"), (99, "命中"), (50, "漏检"), (80, "漏检")]
fig, axes = plt.subplots(len(base_cases), 1, figsize=(11.2, 9.6), dpi=170)
for ax, (f, tag) in zip(axes, base_cases):
    im = frames[f][y0:y1, x0:x1].copy()
    for b in by_frame[f]["det13"]:
        x, y, w, h, cnt = b
        if x + w >= x0 and x <= x1 and y + h >= y0 and y <= y1:
            draw_box(im, [x - x0, y - y0, w, h], (0, 0, 255), 2)
    g = gt_box(f)
    draw_box(im, [g[0] - x0, g[1] - y0, g[2], g[3]], (0, 255, 0), 2)
    best = max([iou(b[:4], g) for b in by_frame[f]["det13"]], default=0.0)
    hit = best >= 0.4
    ax.imshow(bgr2rgb(im))
    ax.set_xlim(0, x1 - x0); ax.set_ylim(y1 - y0, 0)
    ax.set_xticks([]); ax.set_yticks([])
    color = "#1E7B34" if hit else "#B03A2E"
    ax.set_title(f"第 {f} 帧  |  基线结果：{tag}（最佳 IoU = {best:.2f}）  红框：MergeThreshold=13 的级联输出；绿框：真值",
                 fontsize=9.8, loc="left", color=color)
    for s in ax.spines.values():
        s.set_color("#888888"); s.set_linewidth(0.6)
plt.tight_layout(h_pad=0.55)
plt.savefig(FIG / "fig3_baseline_keyframes.jpg", bbox_inches="tight", facecolor="white")
plt.close(fig)

# ---------------------------------------------------------------- 图4 改进轨迹关键帧
src_cn = {"anchor": "检测锚点", "interp": "样条插值", "extrap": "线性外推"}
show_f = [0, 10, 20, 50, 60, 80, 100, 103]
fig, axes = plt.subplots(4, 2, figsize=(11.2, 7.4), dpi=175)
for ax, f in zip(axes.ravel(), show_f):
    box = track["frames"][str(f)]["box"]
    src = track["frames"][str(f)]["src"]
    cx = box[0] + box[2] / 2
    cx0 = int(max(0, min(1600 - 360, cx - 180)))
    cy0, cy1 = 425, 620
    im = frames[f][cy0:cy1, cx0:cx0 + 360].copy()
    draw_box(im, [box[0] - cx0, box[1] - cy0, box[2], box[3]], (30, 210, 30), 2)
    g = gt_box(f)
    x1g, y1g, x2g, y2g = int(g[0] - cx0), int(g[1] - cy0), int(g[0] + g[2] - cx0), int(g[1] + g[3] - cy0)
    cv2.rectangle(im, (x1g, y1g), (x2g, y2g), (0, 220, 255), 1)
    ax.imshow(bgr2rgb(im))
    ax.set_xlim(0, 360); ax.set_ylim(cy1 - cy0, 0)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(f"第 {f} 帧  IoU={iou(box, g):.2f}  （{src_cn[src]}）", fontsize=10, loc="left")
    for s in ax.spines.values():
        s.set_color("#888888"); s.set_linewidth(0.6)
plt.tight_layout(h_pad=0.9, w_pad=0.8)
plt.savefig(FIG / "fig4_improved_keyframes.jpg", bbox_inches="tight", facecolor="white")
plt.close(fig)

# ---------------------------------------------------------------- 图5 指标对比
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.1), dpi=180, gridspec_kw={"width_ratios": [1.15, 1]})
thrs = [5, 8, 11, 13]
rec = [metrics["baseline"][str(t)]["recall"] for t in thrs]
prec = [metrics["baseline"][str(t)]["precision"] for t in thrs]
f1 = [metrics["baseline"][str(t)]["f1"] for t in thrs]
ax1.plot(thrs, rec, "o-", color="#2E75B6", lw=2.2, ms=7, label="召回率 Recall")
ax1.plot(thrs, prec, "s-", color="#C55A11", lw=2.2, ms=7, label="准确率 Precision")
ax1.plot(thrs, f1, "^-", color="#548235", lw=2.2, ms=7, label="F1")
for t, r, p, fv in zip(thrs, rec, prec, f1):
    ax1.annotate(f"{r:.3f}", (t, r), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=8.5, color="#2E75B6")
    ax1.annotate(f"{p:.3f}", (t, p), xytext=(0, -14), textcoords="offset points", ha="center", fontsize=8.5, color="#C55A11")
ax1.set_xticks(thrs); ax1.set_xlabel("MergeThreshold", fontsize=10.5)
ax1.set_ylabel("指标值", fontsize=10.5)
ax1.set_ylim(0, 0.58)
ax1.set_title("(a) 基线：不同 MergeThreshold 的检测性能", fontsize=11.2)
ax1.grid(axis="y", ls="--", alpha=0.35)
ax1.legend(fontsize=8.8, loc="upper right", ncol=3, frameon=True, framealpha=0.95, edgecolor="#DDDDDD",
           borderpad=0.45, columnspacing=1.0, handlelength=1.6)
ax1.spines[["top", "right"]].set_visible(False)

b13 = metrics["baseline"]["13"]; imp = metrics["improved"]
x = np.arange(3); w = 0.34
vals_b = [b13["precision"], b13["recall"], b13["f1"]]
vals_i = [imp["precision"], imp["recall"], imp["f1"]]
bars1 = ax2.bar(x - w / 2, vals_b, w, color="#B4C7E7", edgecolor="#2E75B6", label="基线（MergeThreshold=13）")
bars2 = ax2.bar(x + w / 2, vals_i, w, color="#A9D18E", edgecolor="#38761D", label="本文后处理")
for bars in (bars1, bars2):
    for b in bars:
        h = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2, h + 0.02, f"{h:.3f}", ha="center", va="bottom", fontsize=8.8)
ax2.set_xticks(x); ax2.set_xticklabels(["Precision", "Recall", "F1"])
ax2.set_ylim(0, 1.32); ax2.set_ylabel("指标值", fontsize=10.5)
ax2.set_title("(b) 基线最优配置与改进后处理对比", fontsize=11.2)
ax2.grid(axis="y", ls="--", alpha=0.35)
ax2.legend(fontsize=8.5, loc="upper left", frameon=True, framealpha=0.95, edgecolor="#DDDDDD")
ax2.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.savefig(FIG / "fig5_metrics.png", bbox_inches="tight", facecolor="white")
plt.close(fig)

# ---------------------------------------------------------------- 图6 逐帧 IoU
fs = np.arange(0, 104)
base_iou = []
for f in fs:
    base_iou.append(max([iou(b[:4], gt_box(f)) for b in by_frame[int(f)]["det13"]], default=0.0))
imp_iou = [iou(track["frames"][str(int(f))]["box"], gt_box(int(f))) for f in fs]
fig, ax = plt.subplots(figsize=(11.2, 4.0), dpi=180)
ax.fill_between(fs, 0, 0.4, color="#F4CCCC", alpha=0.22)
ax.axhline(0.4, color="#C0392B", ls="--", lw=1.4, label="命中判定阈值 IoU = 0.4")
ax.plot(fs, base_iou, color="#9E9E9E", lw=1.2, alpha=0.9, label="基线 MergeThreshold=13 最佳 IoU")
ax.scatter(fs, base_iou, c=["#C0392B" if v < 0.4 else "#E69138" for v in base_iou], s=18, zorder=3)
ax.plot(fs, imp_iou, color="#2E8B57", lw=2.5, label=f"改进轨迹 IoU（均值 {np.mean(imp_iou):.3f}）")
ax.axvspan(42.5, 58.5, color="#FCE5CD", alpha=0.45, zorder=0)
ax.axvspan(68.5, 98.5, color="#D9EAD3", alpha=0.35, zorder=0)
ax.text(50.5, 0.93, "白车重叠区\n基线漏检", ha="center", fontsize=9, color="#8A4B08")
ax.text(83.5, 0.93, "白色货车/树影区\n基线漏检", ha="center", fontsize=9, color="#2D5A1E")
ax.set_xlim(0, 103); ax.set_ylim(0, 1.06)
ax.set_xlabel("帧序号", fontsize=10.5); ax.set_ylabel("与真值框的 IoU", fontsize=10.5)
ax.set_title("逐帧 IoU 对比（0–103 帧，目标清晰可见区间）", fontsize=11.5)
ax.grid(axis="y", ls="--", alpha=0.3)
ax.legend(fontsize=8.8, loc="lower right", ncol=1, framealpha=0.92)
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.savefig(FIG / "fig6_iou_curve.png", bbox_inches="tight", facecolor="white")
plt.close(fig)

# ---------------------------------------------------------------- 图7 轨迹对比
t_all = np.arange(0, 104)
gx = [gt_box(int(f))[0] + gt_box(int(f))[2] / 2 for f in t_all]
gy = [gt_box(int(f))[1] + gt_box(int(f))[3] / 2 for f in t_all]
tx = [track["frames"][str(int(f))]["box"][0] + track["frames"][str(f)]["box"][2] / 2 for f in t_all]
ty = [track["frames"][str(int(f))]["box"][1] + track["frames"][str(f)]["box"][3] / 2 for f in t_all]
bx_hit, by_hit, bt_hit = [], [], []
for f in t_all:
    dets = by_frame[int(f)]["det13"]
    if not dets:
        continue
    b = max(dets, key=lambda b: iou(b[:4], gt_box(int(f))))
    if iou(b[:4], gt_box(int(f))) >= 0.4:
        bt_hit.append(int(f)); bx_hit.append(b[0] + b[2] / 2); by_hit.append(b[1] + b[3] / 2)
# 所有 ROI 候选（浅灰背景点）
gray_x, gray_y = [], []
for f in t_all:
    for b in by_frame[int(f)]["det5"]:
        x, y, w, h, cnt = b
        if 470 <= y + h / 2 <= 590 and 60 <= w <= 105 and 50 <= h <= 90:
            gray_x.append(int(f)); gray_y.append(y + h / 2)

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11.2, 5.9), dpi=180, sharex=True)
for ax in (ax1, ax2):
    ax.axvspan(42.5, 58.5, color="#FCE5CD", alpha=0.55, zorder=0)
    ax.axvspan(68.5, 98.5, color="#D9EAD3", alpha=0.50, zorder=0)
    ax.grid(ls="--", alpha=0.28)
    ax.spines[["top", "right"]].set_visible(False)
ax1.scatter(gray_x, gray_y, s=12, color="#BDBDBD", alpha=0.55, label="ROI 内基线候选（含误检）")
ax1.plot(t_all, gx, color="#111111", ls="--", lw=1.8, label="人工标注真值")
ax1.plot(t_all, tx, color="#2E8B57", lw=2.6, label="改进轨迹中心")
ax1.scatter(bt_hit, bx_hit, s=30, facecolors="none", edgecolors="#C0392B", lw=1.3, zorder=4, label="基线命中框中心")
ax1.set_ylabel("目标中心 X / 像素", fontsize=10.5)
ax1.set_title("目标运动轨迹与基线候选分布对比", fontsize=11.5)
ax1.legend(fontsize=8.6, loc="upper left", ncol=2, frameon=False)
ax1.text(50.5, 1180, "白车重叠区", ha="center", fontsize=9, color="#8A4B08")
ax1.text(83.5, 1180, "白色货车/树影区", ha="center", fontsize=9, color="#2D5A1E")
ax2.plot(t_all, gy, color="#111111", ls="--", lw=1.8, label="人工标注真值")
ax2.plot(t_all, ty, color="#2E8B57", lw=2.6, label="改进轨迹中心")
ax2.scatter(bt_hit, by_hit, s=30, facecolors="none", edgecolors="#C0392B", lw=1.3, zorder=4)
ax2.set_ylabel("目标中心 Y / 像素", fontsize=10.5); ax2.set_xlabel("帧序号", fontsize=10.5)
ax2.set_ylim(495, 545); ax2.set_xlim(0, 103)
plt.tight_layout()
plt.savefig(FIG / "fig7_trajectory.png", bbox_inches="tight", facecolor="white")
plt.close(fig)

# ---------------------------------------------------------------- 图8 误差案例
cases = [
    (50, "白车背景重叠：目标轮廓被车身强边缘淹没，基线漏检", (528, 482, 70, 66), (420, 660), (430, 610)),
    (80, "白色货车与树影干扰：基线漏检", (900, 486, 76, 68), (790, 1060), (425, 610)),
    (0, "右侧树干/枝叶产生强 HOG 响应：级联误检", None, (1220, 1450), (310, 480)),
    (80, "路沿与阴影区域的固定误检（count=45）", None, (1090, 1300), (640, 790)),
]
fig, axes = plt.subplots(2, 2, figsize=(10.4, 5.9), dpi=175)
for idx, (ax, (f, title, gt_opt, (xx0, xx1), (yy0, yy1))) in enumerate(zip(axes.ravel(), cases)):
    im = frames[f][yy0:yy1, xx0:xx1].copy()
    for b in by_frame[f]["det13"]:
        x, y, w, h, cnt = b
        if x + w >= xx0 and x <= xx1 and y + h >= yy0 and y <= yy1:
            draw_box(im, [x - xx0, y - yy0, w, h], (0, 0, 255), 2)
            cv2.putText(im, f"count={cnt}", (max(2, int(x - xx0)), max(16, int(y - yy0) - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1, cv2.LINE_AA)
    if gt_opt is not None:
        g = gt_box(f)
        draw_box(im, [g[0] - xx0, g[1] - yy0, g[2], g[3]], (0, 255, 0), 2)
    ax.imshow(bgr2rgb(im))
    ax.set_xlim(0, xx1 - xx0); ax.set_ylim(yy1 - yy0, 0)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(f"({chr(97+idx)}) 第 {f} 帧：{title}", fontsize=9.4, loc="left")
    for s in ax.spines.values():
        s.set_color("#888888"); s.set_linewidth(0.6)
plt.tight_layout(h_pad=0.8, w_pad=0.8)
plt.savefig(FIG / "fig8_error_cases.jpg", bbox_inches="tight", facecolor="white")
plt.close(fig)

# ---------------------------------------------------------------- 标注结果视频
from PIL import Image, ImageDraw, ImageFont
FONT_PATH = r"C:\Windows\Fonts\msyh.ttc"
font_big = ImageFont.truetype(FONT_PATH, 26)
font_mid = ImageFont.truetype(FONT_PATH, 20)

ff = subprocess.Popen(
    ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-vcodec", "rawvideo",
     "-pix_fmt", "bgr24", "-s", "1600x900", "-r", "15", "-i", "-",
     "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "21", "-movflags", "+faststart", str(VIDEO)],
    stdin=subprocess.PIPE
)
for f, fr in enumerate(frames):
    rgb = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
    img = Image.fromarray(rgb).convert("RGBA")
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    dr = ImageDraw.Draw(overlay)
    # 顶栏
    dr.rectangle([0, 0, 1600, 86], fill=(20, 28, 38, 180))
    dr.text((24, 12), "HOG 级联目标检测与轨迹后处理", font=font_big, fill=(255, 255, 255, 255))
    dr.text((24, 50), "红框：原始级联（MergeThreshold=13）    绿框：本文时序后处理轨迹",
            font=font_mid, fill=(235, 235, 235, 240))
    # 帧号
    dr.text((1380, 26), f"frame {f:03d} / 142", font=font_mid, fill=(255, 255, 255, 245))
    # 画基线框
    for b in by_frame[f]["det13"]:
        x, y, w, h, cnt = b
        dr.rectangle([x, y, x + w, y + h], outline=(235, 60, 50, 235), width=3)
    # 轨迹框
    if str(f) in track["frames"]:
        x, y, w, h = track["frames"][str(f)]["box"]
        dr.rectangle([x, y, x + w, y + h], outline=(40, 220, 90, 255), width=5)
        dr.rectangle([x, y - 34, x + 170, y], fill=(40, 160, 70, 205))
        dr.text((x + 8, y - 32), "骑行者（轨迹平滑）", font=font_mid, fill=(255, 255, 255, 255))
        if 104 <= f <= 142:
            pass
    elif f > 103:
        dr.rectangle([24, 118, 470, 166], fill=(20, 28, 38, 170))
        dr.text((36, 124), "目标进入树后遮挡区，停止输出轨迹", font=font_mid, fill=(255, 230, 160, 255))
    img = Image.alpha_composite(img, overlay).convert("RGB")
    ff.stdin.write(cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR).tobytes())
ff.stdin.close()
ff.wait()
print("video saved:", VIDEO, VIDEO.stat().st_size)
print("figures:", [p.name for p in sorted(FIG.iterdir())])