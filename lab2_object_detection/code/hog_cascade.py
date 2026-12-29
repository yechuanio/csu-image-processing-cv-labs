# -*- coding: utf-8 -*-
"""HOG 级联分类器的纯 Python/NumPy 推理实现。

读取 MATLAB trainCascadeObjectDetector 导出的 lowerFAR.xml
(<featureType>HOG</featureType>, width=38, height=32)，
复现 OpenCV 2.4 cascadedetect 中 HOGEvaluator 的积分方向直方图特征，
并用多尺度滑动窗口 + 阈值合并完成检测。
"""
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np


class HOGFeatures:
    """积分方向直方图 HOG 特征（9 个无符号方向区间，2×2 cell 块）。"""

    def __init__(self, gray, win_w=38, win_h=32):
        g = gray.astype(np.float32)
        h, w = g.shape
        # 中心差分，边界 replicate（与 OpenCV BORDER_REPLICATE 一致）
        gx = np.empty_like(g)
        gy = np.empty_like(g)
        gx[:, 0] = g[:, 1] - g[:, 0]
        gx[:, -1] = g[:, -1] - g[:, -2]
        gx[:, 1:-1] = g[:, 2:] - g[:, :-2]
        gy[0, :] = g[1, :] - g[0, :]
        gy[-1, :] = g[-1, :] - g[-2, :]
        gy[1:-1, :] = g[2:, :] - g[:-2, :]
        mag = np.sqrt(gx * gx + gy * gy).astype(np.float32)
        ang = np.arctan2(gy, gx)
        ang = np.where(ang < 0, ang + 2 * np.pi, ang)
        # 9 个无符号方向 bin（20° 一个），折叠 180°~360°
        a = ang.astype(np.float32) * (9.0 / np.pi) - 0.5
        bidx = np.floor(a).astype(np.int32)
        bidx = np.where(bidx < 0, bidx + 9, bidx)
        bidx = np.where(bidx >= 9, bidx - 9, bidx)
        # 每个 bin 的幅值积分图 + 总幅值积分图
        hists = []
        for b in range(9):
            m = np.where(bidx == b, mag, 0.0).astype(np.float32)
            integ = np.zeros((h + 1, w + 1), np.float32)
            integ[1:, 1:] = np.cumsum(np.cumsum(m, axis=0), axis=1)
            hists.append(integ)
        norm = np.zeros((h + 1, w + 1), np.float32)
        norm[1:, 1:] = np.cumsum(np.cumsum(mag, axis=0), axis=1)
        self.hists = hists
        self.norm = norm
        self.win_w = win_w
        self.win_h = win_h

    @staticmethod
    def _rect_sum(integ, ys, xs, y2s, x2s):
        return integ[y2s, x2s] - integ[ys, x2s] - integ[y2s, xs] + integ[ys, xs]

    def feature_values(self, feats, ys, xs):
        """计算一批特征在窗口左上角网格 (ys, xs) 上的值。

        feats: (n, 6) 数组 [x, y, w, h, bin, cell]
        ys, xs: 形状相同的窗口左上角坐标网格
        返回 (n, ...) 特征值数组。
        """
        n = len(feats)
        out = np.empty((n,) + ys.shape, np.float32)
        for k in range(n):
            x, y, cw, ch, b, cell = [int(v) for v in feats[k]]
            ox = x + (cw if cell % 2 else 0)
            oy = y + (ch if cell >= 2 else 0)
            x2s = xs + ox + cw
            y2s = ys + oy + ch
            num = self._rect_sum(self.hists[b], ys + oy, xs + ox, y2s, x2s)
            # 归一化区域为 2x2 个 cell 组成的 block
            bx2 = xs + x + 2 * cw
            by2 = ys + y + 2 * ch
            den = self._rect_sum(self.norm, ys + y, xs + x, by2, bx2)
            v = np.where(num > 0.001, num / (den + 0.001), 0.0)
            out[k] = v.astype(np.float32)
        return out


class HOGCCascade:
    """MATLAB 导出 HOG 级联分类器（BOOST + stump）推理。"""

    def __init__(self, xml_path):
        root = ET.parse(str(xml_path)).getroot().find("cascade")
        self.win_w = int(root.findtext("width"))
        self.win_h = int(root.findtext("height"))
        self.stages = []
        for st in root.find("stages").findall("_"):
            stage_thr = float(st.findtext("stageThreshold")) - 1e-5
            weaks = []
            for wc in st.find("weakClassifiers").findall("_"):
                nums = [float(v) for v in wc.findtext("internalNodes").split()]
                fidx = int(nums[2])
                thr = float(nums[3])
                leaves = [float(v) for v in wc.findtext("leafValues").split()]
                weaks.append((fidx, thr, leaves[0], leaves[1]))
            self.stages.append((stage_thr, weaks))
        self.feats = []
        for ft in root.find("features").findall("_"):
            x, y, w, h, comp = [int(float(v)) for v in ft.findtext("rect").split()]
            self.feats.append((x, y, w, h, comp % 9, comp // 9))
        self.feats = np.asarray(self.feats, np.int32)

    def detect(self, gray, scale_factor=1.1, step=4,
               min_size_hw=(40, 70), max_size_hw=(80, 140),
               merge_threshold=13, return_raw=False):
        """多尺度检测。min_size_hw/max_size_hw 采用 MATLAB 的 [高 宽] 顺序。"""
        import cv2
        H, W = gray.shape[:2]
        min_h, min_w = min_size_hw
        max_h, max_w = max_size_hw
        raw_rects = []
        raw_counts = []
        factor = 1.0
        while True:
            win_w = int(round(self.win_w * factor))
            win_h = int(round(self.win_h * factor))
            if win_w > max_w or win_h > max_h:
                break
            if win_w < min_w or win_h < min_h:
                factor *= scale_factor
                continue
            sw = int(round(W / factor)); sh = int(round(H / factor))
            if sw < self.win_w + step or sh < self.win_h + step:
                break
            scaled = cv2.resize(gray, (sw, sh), interpolation=cv2.INTER_LINEAR)
            hf = HOGFeatures(scaled, self.win_w, self.win_h)
            ys1 = np.arange(0, sh - self.win_h + 1, step, dtype=np.int32)
            xs1 = np.arange(0, sw - self.win_w + 1, step, dtype=np.int32)
            XS, YS = np.meshgrid(xs1, ys1)
            n_pos = XS.size
            alive = np.ones((YS.shape[0], YS.shape[1]), dtype=bool)
            stage_pass = 0
            for si, (stage_thr, weaks) in enumerate(self.stages):
                fids = np.array([w[0] for w in weaks], dtype=np.int32)
                uniq, inv = np.unique(fids, return_inverse=True)
                # 仅对存活位置的并集计算所需特征
                yy = YS[alive]; xx = XS[alive]
                vals = hf.feature_values(self.feats[uniq], yy, xx)
                scores = np.zeros(yy.shape[0], dtype=np.float32)
                for wi, (fidx, thr, l0, l1) in enumerate(weaks):
                    v = vals[inv[wi]]
                    scores += np.where(v < thr, l0, l1).astype(np.float32)
                passed = scores >= stage_thr
                flat = alive.ravel()
                idxs = np.flatnonzero(flat)
                flat[idxs[~passed]] = False
                if not alive.any():
                    break
                stage_pass = si + 1
            if alive.any():
                yy = YS[alive]; xx = XS[alive]
                # 映射回原图坐标
                rx = np.round(xx * factor).astype(np.int32)
                ry = np.round(yy * factor).astype(np.int32)
                rw = int(np.round(self.win_w * factor))
                rh = int(np.round(self.win_h * factor))
                raw_counts.append((factor, n_pos, int(alive.sum())))
                for a, b in zip(rx.tolist(), ry.tolist()):
                    raw_rects.append((a, b, rw, rh))
            factor *= scale_factor
        if return_raw:
            return raw_rects, raw_counts
        boxes = group_rectangles(raw_rects, merge_threshold)
        return boxes, raw_rects, raw_counts


def group_rectangles(rects, min_neighbors=13, eps=0.2):
    """按重叠关系聚类并合并候选框（等价于常见的 groupRectangles 逻辑）。"""
    if not rects:
        return []
    rs = np.array(rects, dtype=np.float32)
    n = len(rs)
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    # 相似度：相对位置和尺寸差在 eps 内
    for i in range(n):
        xi, yi, wi, hi = rs[i]
        for j in range(i + 1, n):
            xj, yj, wj, hj = rs[j]
            dx = eps * (wi + wj) * 0.5
            dy = eps * (hi + hj) * 0.5
            if abs(xi - xj) <= dx and abs(yi - yj) <= dy and \
               abs((wi - wj)) <= eps * (wi + wj) and abs((hi - hj)) <= eps * (hi + hj):
                union(i, j)
    clusters = {}
    for i in range(n):
        clusters.setdefault(find(i), []).append(i)
    boxes = []
    for idxs in clusters.values():
        if len(idxs) >= min_neighbors:
            arr = rs[idxs]
            boxes.append([int(round(arr[:, 0].mean())), int(round(arr[:, 1].mean())),
                          int(round(arr[:, 2].mean())), int(round(arr[:, 3].mean())),
                          len(idxs)])
    boxes.sort(key=lambda b: -b[4])
    return boxes
