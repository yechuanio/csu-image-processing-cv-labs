# -*- coding: utf-8 -*-
"""对 intersection.avi 逐帧运行 HOG 级联检测，保存多阈值候选框。
用法: python code/run_detection.py [bikeDetection目录]
依赖: numpy、OpenCV 4.10（需能读取 rawvideo AVI，并提供 groupRectangles）
"""
import json
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
BASE = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "bikeDetection"
sys.path.insert(0, str(ROOT / "code"))
import cv2
import numpy as np
from hog_cascade import HOGCCascade

det = HOGCCascade(BASE / "lowerFAR.xml")
cap = cv2.VideoCapture(str(BASE / "intersection.avi"))
rows = []
t0 = time.time()
fi = 0
while True:
    ok, fr = cap.read()
    if not ok:
        break
    gray = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
    ts = time.time()
    raw, counts = det.detect(gray, step=2, return_raw=True)
    dt = time.time() - ts
    rects_xywh = [[x, y, x + w, y + h] for x, y, w, h in raw]
    rec = {"frame": fi, "n_raw": len(raw), "runtime": round(dt, 3), "raw": raw}
    for thr in [5, 8, 11, 13]:
        if rects_xywh:
            boxes, weights = cv2.groupRectangles(rects_xywh, thr, 0.2)
            dets = [[int(b[0]), int(b[1]), int(b[2] - b[0]), int(b[3] - b[1]), int(wt)]
                    for b, wt in zip(boxes, weights)]
        else:
            dets = []
        rec[f"det{thr}"] = dets
    rows.append(rec)
    fi += 1
cap.release()
out = ROOT / "results" / "data" / "cascade_all.json"
out.parent.mkdir(parents=True, exist_ok=True)
json.dump(rows, open(out, "w", encoding="utf-8"), ensure_ascii=False)
print("frames", fi, "total", round(time.time() - t0, 1), "s",
      "avg", round(sum(r["runtime"] for r in rows) / len(rows), 3))
for thr in [5, 8, 11, 13]:
    counts = [len(r[f"det{thr}"]) for r in rows]
    print("thr", thr, "total boxes", sum(counts),
          "frames with box", sum(c > 0 for c in counts), "avg/frame", round(np.mean(counts), 2))
