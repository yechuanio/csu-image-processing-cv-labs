# -*- coding: utf-8 -*-
"""
手部运动的光流估计实验：主实验脚本
运行环境：Python 3.13, NumPy, OpenCV(contrib 非必需), Matplotlib, pandas
输出：results/data/*.csv 与 results/figures/*.png
"""
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colormaps
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import flowlib as fl

VIDEO = ROOT / "opticalFlow" / "thumb.avi"
FIG = ROOT / "results" / "figures"
DATA = ROOT / "results" / "data"
FIG.mkdir(parents=True, exist_ok=True)
DATA.mkdir(parents=True, exist_ok=True)

# ----------------------------------------------------------------------------
# 全局绘图风格
# ----------------------------------------------------------------------------
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.size"] = 11
plt.rcParams["axes.titlesize"] = 13
plt.rcParams["axes.labelsize"] = 12
plt.rcParams["savefig.dpi"] = 200

LK_DEFAULT = dict(levels=3, win=15, iters=3, noise_thr=2e-4)
FB_DEFAULT = dict(pyr_scale=0.5, levels=3, winsize=15, iterations=3, poly_n=5, poly_sigma=1.2)
HS_DEFAULT = dict(alpha=0.1, iters=120, levels=3, warped=True)


def pair_masks(frames, gray, i):
    """Return dynamic region mask and static background mask for pair i -> i+1."""
    diff = np.abs(gray[i + 1] - gray[i]) * 255.0
    dyn = cv2.dilate((diff > 8).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    s0 = fl.skin_mask(frames[i])
    s1 = fl.skin_mask(frames[i + 1])
    skin = s0 | s1
    bg = ~(cv2.dilate(skin.astype(np.uint8), np.ones((61, 61), np.uint8)).astype(bool))
    return diff, dyn, bg, skin


def flow_stats(flow, a, b, dyn, bg):
    mag = np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2)
    return dict(
        dyn_mean=float(mag[dyn].mean()),
        dyn_p95=float(np.percentile(mag[dyn], 95)),
        dyn_max=float(mag[dyn].max()),
        bg_mean=float(mag[bg].mean()),
        valid_pct=float((mag > 0.05).mean() * 100.0),
        residual=fl.warp_residual(a, b, flow),
    )


# ----------------------------------------------------------------------------
# 绘图辅助
# ----------------------------------------------------------------------------
def quiver_mag(ax, frame_bgr, flow, step=24, scale=1.2, vmax=30.0,
               min_mag=0.8, cmap_name="turbo", width=0.0022):
    h, w = flow.shape[:2]
    ax.imshow(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
    ys = np.arange(step // 2, h, step)
    xs = np.arange(step // 2, w, step)
    xx, yy = np.meshgrid(xs, ys)
    u = flow[yy, xx, 0]
    v = flow[yy, xx, 1]
    mag = np.sqrt(u * u + v * v)
    keep = mag > min_mag
    cmap = colormaps[cmap_name]
    colors = cmap(Normalize(0, vmax)(mag[keep]))
    ax.quiver(xx[keep], yy[keep], u[keep], v[keep], color=colors,
              angles="xy", scale_units="xy", scale=1.0 / scale, width=width,
              headwidth=3.6, headlength=4.4, headaxislength=3.8, minlength=0.05)
    ax.set_xlim(0, w)
    ax.set_ylim(h, 0)
    ax.set_xticks([])
    ax.set_yticks([])


def mag_overlay(ax, frame_bgr, flow, vmax=30.0, cmap_name="turbo",
                noise_floor=0.09, cut=0.8):
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    ax.imshow(gray, cmap="gray", vmin=0, vmax=1)
    mag = np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2)
    cmap = colormaps[cmap_name]
    rgba = cmap(np.clip(mag / vmax, 0.0, 1.0))
    rgba[..., 3] = np.clip((mag - cut) / (noise_floor * vmax), 0.0, 0.86)
    ax.imshow(rgba)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlim(0, flow.shape[1])
    ax.set_ylim(flow.shape[0], 0)


def add_colorbar(fig, vmax, label, cmap_name="turbo", rect=(0.30, 0.055, 0.40, 0.020)):
    sm = ScalarMappable(norm=Normalize(0, vmax), cmap=colormaps[cmap_name])
    sm.set_array([])
    cax = fig.add_axes(rect)
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cb.set_label(label, fontsize=11.5)
    cb.ax.tick_params(labelsize=10)
    return cb


# ----------------------------------------------------------------------------
def main():
    t_start = time.time()
    frames = fl.load_frames(str(VIDEO))
    n = len(frames)
    h, w = frames[0].shape[:2]
    gray = [fl.gray01(f) for f in frames]
    info = dict(width=int(w), height=int(h), n_frames=int(n), fps=30.0,
                duration_s=round(n / 30.0, 3), codec="MJPEG",
                pixel_format="yuvj420p")
    (DATA / "video_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print("video:", info)

    # ------------------------------------------------------------------
    # 1. 全序列：帧差与两种稠密方法的时间曲线
    # ------------------------------------------------------------------
    rows = []
    for i in range(n - 1):
        a, b = gray[i], gray[i + 1]
        diff, dyn, bg, skin = pair_masks(frames, gray, i)
        u, v = fl.dense_lk(a, b, **LK_DEFAULT)
        lk = np.dstack([u, v]).astype(np.float32)
        fb = fl.farneback(a, b, **FB_DEFAULT)
        ml = np.sqrt((lk ** 2).sum(-1))
        mf = np.sqrt((fb ** 2).sum(-1))
        rows.append(dict(
            pair=i + 1,
            diff_mean=float(diff.mean()),
            diff_dyn_frac=float((diff > 8).mean() * 100.0),
            lk_dyn=float(ml[dyn].mean()), lk_p95=float(np.percentile(ml[dyn], 95)),
            lk_bg=float(ml[bg].mean()), lk_valid=float((ml > 0.05).mean() * 100.0),
            lk_res=fl.warp_residual(a, b, lk),
            fb_dyn=float(mf[dyn].mean()), fb_p95=float(np.percentile(mf[dyn], 95)),
            fb_bg=float(mf[bg].mean()), fb_res=fl.warp_residual(a, b, fb),
        ))
    temporal = pd.DataFrame(rows)
    temporal.to_csv(DATA / "temporal_lk_fb.csv", index=False, encoding="utf-8-sig")
    print("temporal done", round(time.time() - t_start, 1), "s")

    # ------------------------------------------------------------------
    # 2. 三个运动阶段的关键帧对：LK、Farneback、HS
    # ------------------------------------------------------------------
    key_pairs = {"张开(第8→9帧)": 7, "停顿(第25→26帧)": 24, "闭合(第42→43帧)": 41}
    key_flows = {}
    key_rows = []
    for name, i in key_pairs.items():
        a, b = gray[i], gray[i + 1]
        diff, dyn, bg, skin = pair_masks(frames, gray, i)
        t0 = time.time(); u, v = fl.dense_lk(a, b, **LK_DEFAULT); t_lk = time.time() - t0
        lk = np.dstack([u, v]).astype(np.float32)
        t0 = time.time(); fb = fl.farneback(a, b, **FB_DEFAULT); t_fb = time.time() - t0
        t0 = time.time(); uh, vh = fl.horn_schunck(a, b, **HS_DEFAULT); t_hs = time.time() - t0
        hs = np.dstack([uh, vh]).astype(np.float32)
        key_flows[name] = dict(i=i, lk=lk, fb=fb, hs=hs, dyn=dyn, bg=bg)
        for mname, flow, dt in [("稠密LK", lk, t_lk), ("Farneback", fb, t_fb), ("Horn-Schunck", hs, t_hs)]:
            st = flow_stats(flow, a, b, dyn, bg)
            # signed mean velocity in dynamic region (direction check)
            st["mean_u"] = float(flow[..., 0][dyn].mean())
            st["mean_v"] = float(flow[..., 1][dyn].mean())
            st.update(dict(phase=name, method=mname, runtime_s=dt))
            key_rows.append(st)
        print("key", name, "done", round(time.time() - t_start, 1), "s")
    pd.DataFrame(key_rows).to_csv(DATA / "key_phases.csv", index=False, encoding="utf-8-sig")

    # 方法对比（第8→9帧）
    comp_rows = [r for r in key_rows if r["phase"] == "张开(第8→9帧)"]
    pd.DataFrame(comp_rows).to_csv(DATA / "method_compare.csv", index=False, encoding="utf-8-sig")

    # ------------------------------------------------------------------
    # 3. 稠密 LK 参数扫描（第8→9帧）
    # ------------------------------------------------------------------
    i = 7
    a, b = gray[i], gray[i + 1]
    diff, dyn, bg, skin = pair_masks(frames, gray, i)
    lk_flows = {}

    def lk_scan(**kw):
        p = dict(LK_DEFAULT); p.update(kw)
        t0 = time.time(); u, v = fl.dense_lk(a, b, **p); dt = time.time() - t0
        flow = np.dstack([u, v]).astype(np.float32)
        st = flow_stats(flow, a, b, dyn, bg); st["runtime_s"] = dt
        st.update(kw)
        return st, flow

    thr_rows = []; thr_flows = {}
    for thr in [5e-5, 2e-4, 1e-3, 2e-3, 4e-3, 1e-2]:
        st, flow = lk_scan(noise_thr=thr); thr_rows.append(st)
        if thr in (5e-5, 2e-4, 4e-3):
            thr_flows[thr] = flow
    pd.DataFrame(thr_rows).to_csv(DATA / "sweep_lk_threshold.csv", index=False, encoding="utf-8-sig")

    win_rows = []; win_flows = {}
    for win in [7, 11, 15, 25, 41]:
        st, flow = lk_scan(win=win); win_rows.append(st)
        if win in (7, 15, 41):
            win_flows[win] = flow
    pd.DataFrame(win_rows).to_csv(DATA / "sweep_lk_window.csv", index=False, encoding="utf-8-sig")

    lev_rows = []; lev_flows = {}
    for lev in [1, 2, 3, 4]:
        st, flow = lk_scan(levels=lev); lev_rows.append(st)
        if lev in (1, 2, 3):
            lev_flows[lev] = flow
    pd.DataFrame(lev_rows).to_csv(DATA / "sweep_lk_levels.csv", index=False, encoding="utf-8-sig")

    it_rows = []
    for it in [1, 2, 3, 5, 8]:
        st, _ = lk_scan(iters=it); it_rows.append(st)
    pd.DataFrame(it_rows).to_csv(DATA / "sweep_lk_iters.csv", index=False, encoding="utf-8-sig")
    print("LK sweeps done", round(time.time() - t_start, 1), "s")

    # ------------------------------------------------------------------
    # 4. Farneback 参数扫描
    # ------------------------------------------------------------------
    fb_rows = []; fb_flows = {}
    fb_cases = [
        dict(winsize=9), dict(winsize=15), dict(winsize=31),
        dict(poly_n=7, poly_sigma=1.5), dict(levels=2), dict(levels=4),
        dict(iterations=1), dict(iterations=3), dict(iterations=5), dict(iterations=10),
    ]
    for case in fb_cases:
        p = dict(FB_DEFAULT); p.update(case)
        t0 = time.time(); flow = fl.farneback(a, b, **p); dt = time.time() - t0
        st = flow_stats(flow, a, b, dyn, bg); st["runtime_s"] = dt; st.update(p)
        fb_rows.append(st)
        if case in (dict(iterations=1), dict(iterations=3), dict(iterations=5)):
            fb_flows[case["iterations"]] = flow
    pd.DataFrame(fb_rows).to_csv(DATA / "sweep_farneback.csv", index=False, encoding="utf-8-sig")
    print("FB sweep done", round(time.time() - t_start, 1), "s")

    # ------------------------------------------------------------------
    # 5. Horn-Schunck 参数扫描
    # ------------------------------------------------------------------
    hs_rows = []; hs_flows = {}
    for al in [0.02, 0.05, 0.1, 0.2, 0.5]:
        t0 = time.time(); u, v = fl.horn_schunck(a, b, alpha=al, iters=120, levels=3, warped=True); dt = time.time() - t0
        flow = np.dstack([u, v]).astype(np.float32)
        st = flow_stats(flow, a, b, dyn, bg); st.update(dict(alpha=al, iters=120, levels=3, runtime_s=dt)); hs_rows.append(st)
        if al in (0.02, 0.1, 0.5):
            hs_flows[al] = flow
    pd.DataFrame(hs_rows).to_csv(DATA / "sweep_hs_alpha.csv", index=False, encoding="utf-8-sig")
    hs_it_rows = []
    for it in [20, 50, 100, 200]:
        t0 = time.time(); u, v = fl.horn_schunck(a, b, alpha=0.1, iters=it, levels=3, warped=True); dt = time.time() - t0
        flow = np.dstack([u, v]).astype(np.float32)
        st = flow_stats(flow, a, b, dyn, bg); st.update(dict(alpha=0.1, iters=it, levels=3, runtime_s=dt)); hs_it_rows.append(st)
    pd.DataFrame(hs_it_rows).to_csv(DATA / "sweep_hs_iters.csv", index=False, encoding="utf-8-sig")
    print("HS sweeps done", round(time.time() - t_start, 1), "s")

    # ------------------------------------------------------------------
    # 6. 稀疏金字塔 LK：前后向一致性验证 + 长轨迹
    # ------------------------------------------------------------------
    g8 = [f for f in frames]
    g8 = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in g8]
    lk_params = dict(winSize=(21, 21), maxLevel=3,
                     criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
    sparse_rows = []
    for name, i in key_pairs.items():
        mask = (fl.skin_mask(frames[i]).astype(np.uint8)) * 255
        p0 = cv2.goodFeaturesToTrack(g8[i], maxCorners=250, qualityLevel=0.01,
                                     minDistance=10, mask=mask, blockSize=7)
        p1, st1, _ = cv2.calcOpticalFlowPyrLK(g8[i], g8[i + 1], p0, None, **lk_params)
        p0b, st2, _ = cv2.calcOpticalFlowPyrLK(g8[i + 1], g8[i], p1, None, **lk_params)
        ok = (st1.ravel() == 1) & (st2.ravel() == 1)
        fb_err = np.linalg.norm((p0 - p0b).reshape(-1, 2), axis=1)
        disp = np.linalg.norm((p1 - p0).reshape(-1, 2), axis=1)
        moving = disp[ok] > 2.0
        sparse_rows.append(dict(
            phase=name, corners=len(p0), tracked=int(ok.sum()),
            fb_mean=float(fb_err[ok].mean()), fb_median=float(np.median(fb_err[ok])),
            pct_lt_0_5=float((fb_err[ok] < 0.5).mean() * 100),
            pct_lt_1=float((fb_err[ok] < 1.0).mean() * 100),
            moving_points=int(moving.sum()),
            moving_speed_mean=float(disp[ok][moving].mean()) if moving.any() else 0.0,
            moving_speed_median=float(np.median(disp[ok][moving])) if moving.any() else 0.0,
        ))
    sparse_df = pd.DataFrame(sparse_rows)
    sparse_df.to_csv(DATA / "sparse_lk_fb.csv", index=False, encoding="utf-8-sig")
    print(sparse_df.round(2).to_string(index=False))

    # long trajectory 1 -> 25
    mask = (fl.skin_mask(frames[0]).astype(np.uint8)) * 255
    p_init = cv2.goodFeaturesToTrack(g8[0], maxCorners=180, qualityLevel=0.02,
                                     minDistance=14, mask=mask, blockSize=7).reshape(-1, 2)
    lk_tr = dict(winSize=(31, 31), maxLevel=3,
                 criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
    traj = [p_init.copy()]
    alive = np.ones(len(p_init), bool)
    cur = p_init.astype(np.float32).reshape(-1, 1, 2)
    for i in range(0, 24):
        nxt, st, _ = cv2.calcOpticalFlowPyrLK(g8[i], g8[i + 1], cur, None, **lk_tr)
        back, st2, _ = cv2.calcOpticalFlowPyrLK(g8[i + 1], g8[i], nxt, None, **lk_tr)
        fb_err = np.linalg.norm((cur - back).reshape(-1, 2), axis=1)
        alive &= (st.ravel() == 1) & (st2.ravel() == 1) & (fb_err < 1.0)
        cur = nxt
        pp = cur.reshape(-1, 2).copy(); pp[~alive] = np.nan
        traj.append(pp)
    traj = np.array(traj)
    disp_total = np.linalg.norm(traj[-1] - traj[0], axis=1)
    traj_stats = dict(n_initial=int(len(p_init)), n_alive=int(alive.sum()),
                      disp_median=float(np.nanmedian(disp_total)),
                      disp_p95=float(np.nanpercentile(disp_total, 95)),
                      disp_max=float(np.nanmax(disp_total)))
    (DATA / "sparse_trajectory_stats.json").write_text(json.dumps(traj_stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print("trajectory:", traj_stats)

    # ------------------------------------------------------------------
    # 7. 图 1  视频关键帧
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(10.6, 7.5), dpi=200)
    show_idx = [(0, "(a) 第1帧：拇指内收"), (7, "(b) 第8帧：张开过程"),
                (24, "(c) 第25帧：外展保持"), (41, "(d) 第42帧：闭合过程")]
    for ax, (idx, title) in zip(axes.ravel(), show_idx):
        ax.imshow(cv2.cvtColor(frames[idx], cv2.COLOR_BGR2RGB))
        ax.set_title(title, fontsize=13)
        ax.set_xticks([]); ax.set_yticks([])
    plt.subplots_adjust(wspace=0.04, hspace=0.12)
    plt.savefig(FIG / "fig01_video_frames.png", bbox_inches="tight")
    plt.close()

    # ------------------------------------------------------------------
    # 8. 图 2  时间演化曲线
    # ------------------------------------------------------------------
    fig, ax1 = plt.subplots(figsize=(11.0, 5.9), dpi=200)
    x = temporal["pair"].values
    l1, = ax1.plot(x, temporal["lk_dyn"], color="#1f5fbf", lw=2.2, label="稠密LK（动态区均值）")
    l2, = ax1.plot(x, temporal["fb_dyn"], color="#e07b1a", lw=2.0, label="Farneback（动态区均值）")
    ax1.set_xlabel("帧对序号 t → t+1")
    ax1.set_ylabel("动态区域平均光流幅值 / (px·帧$^{-1}$)")
    ax1.set_xlim(1, 50)
    ax1.set_ylim(0, 14.8)
    ax1.grid(alpha=0.25, lw=0.6)
    ax2 = ax1.twinx()
    l3, = ax2.plot(x, temporal["diff_dyn_frac"], color="#2e8b57", lw=1.6, ls="--", label="帧差显著像素占比")
    ax2.set_ylabel("帧差显著像素占比 / %")
    ax2.set_ylim(0, 3.9)

    for xv in (3.5, 22.5, 28.5, 47.5):
        ax1.axvline(xv, color="gray", lw=0.8, ls=":")
    ax1.text(13, 13.9, "张开阶段", ha="center", fontsize=11.5, color="#333333")
    ax1.text(25.5, 13.9, "停顿", ha="center", fontsize=11.5, color="#333333")
    ax1.text(38, 13.9, "闭合阶段", ha="center", fontsize=11.5, color="#333333")
    ax1.annotate("第8→9帧  11.99", xy=(8, temporal.loc[7, "lk_dyn"]), xytext=(10.2, 10.9),
                 fontsize=9.5, color="#1f5fbf",
                 arrowprops=dict(arrowstyle="->", color="#1f5fbf", lw=1.0))
    ax1.annotate("第42→43帧  10.54", xy=(42, temporal.loc[41, "lk_dyn"]), xytext=(41.5, 12.4),
                 fontsize=9.5, color="#1f5fbf",
                 arrowprops=dict(arrowstyle="->", color="#1f5fbf", lw=1.0))
    ax1.annotate("第25→26帧  1.15", xy=(25, temporal.loc[24, "lk_dyn"]), xytext=(18.2, 2.0),
                 fontsize=9.5, color="#1f5fbf",
                 arrowprops=dict(arrowstyle="->", color="#1f5fbf", lw=1.0))
    lines = [l1, l2, l3]
    ax1.legend(lines, [l.get_label() for l in lines], loc="upper center",
               bbox_to_anchor=(0.5, -0.16), ncol=3, frameon=False, fontsize=10.5)
    plt.subplots_adjust(bottom=0.26)
    plt.savefig(FIG / "fig02_temporal.png", bbox_inches="tight")
    plt.close()

    # ------------------------------------------------------------------
    # 9. 图 3  三种方法对比（第8→9帧）
    # ------------------------------------------------------------------
    kf = key_flows["张开(第8→9帧)"]
    i = kf["i"]
    fig, axes = plt.subplots(2, 2, figsize=(11.0, 7.9), dpi=200)
    titles = ["(a) 第8帧原图", "(b) 稠密 Lucas-Kanade", "(c) Farneback", "(d) Horn-Schunck"]
    items = [None, kf["lk"], kf["fb"], kf["hs"]]
    for ax, title, flow in zip(axes.ravel(), titles, items):
        if flow is None:
            ax.imshow(cv2.cvtColor(frames[i], cv2.COLOR_BGR2RGB)); ax.set_xticks([]); ax.set_yticks([])
        else:
            quiver_mag(ax, frames[i], flow, step=24, scale=1.2, vmax=30.0, min_mag=0.8, width=0.0020)
        ax.set_title(title, fontsize=13)
    add_colorbar(fig, 30.0, "位移幅值 / (px·帧$^{-1}$)　（箭头方向表示运动方向，放大倍数相同）",
                 rect=(0.24, 0.045, 0.52, 0.020))
    plt.subplots_adjust(bottom=0.13)
    plt.savefig(FIG / "fig03_method_compare.png", bbox_inches="tight")
    plt.close()

    # ------------------------------------------------------------------
    # 10. 图 4  稠密LK三个阶段（箭头 + 幅值叠加）
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(3, 2, figsize=(11.0, 12.6), dpi=200)
    for row, (name, kf) in enumerate(key_flows.items()):
        i = kf["i"]
        axL, axR = axes[row, 0], axes[row, 1]
        quiver_mag(axL, frames[i], kf["lk"], step=24, scale=1.2, vmax=30.0, min_mag=0.8, width=0.0020)
        axL.set_title(f"({'abc'[row]}1) {name}：LK光流矢量", fontsize=12)
        mag_overlay(axR, frames[i], kf["lk"], vmax=30.0)
        axR.set_title(f"({'abc'[row]}2) {name}：位移幅值", fontsize=12)
    add_colorbar(fig, 30.0, "位移幅值 / (px·帧$^{-1}$)", rect=(0.30, 0.025, 0.40, 0.014))
    plt.subplots_adjust(hspace=0.18, wspace=0.04, bottom=0.065)
    plt.savefig(FIG / "fig04_lk_three_phases.png", bbox_inches="tight")
    plt.close()

    # ------------------------------------------------------------------
    # 11. 图 5  LK 参数影响：阈值与金字塔
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(2, 3, figsize=(11.0, 6.9), dpi=200)
    for ax, thr in zip(axes[0], [5e-5, 2e-4, 4e-3]):
        mag_overlay(ax, frames[i], thr_flows[thr], vmax=30.0)
    axes[0, 0].set_title("(a) NoiseThreshold = 5×10$^{-5}$\n（阈值过小）", fontsize=11.5)
    axes[0, 1].set_title("(b) NoiseThreshold = 2×10$^{-4}$\n（基准）", fontsize=11.5)
    axes[0, 2].set_title("(c) NoiseThreshold = 4×10$^{-3}$\n（阈值过大）", fontsize=11.5)
    for ax, lev in zip(axes[1], [1, 2, 3]):
        mag_overlay(ax, frames[i], lev_flows[lev], vmax=30.0)
    axes[1, 0].set_title("(d) 金字塔层数 = 1", fontsize=11.5)
    axes[1, 1].set_title("(e) 金字塔层数 = 2", fontsize=11.5)
    axes[1, 2].set_title("(f) 金字塔层数 = 3（基准）", fontsize=11.5)
    add_colorbar(fig, 30.0, "位移幅值 / (px·帧$^{-1}$)", rect=(0.30, 0.045, 0.40, 0.021))
    plt.subplots_adjust(hspace=0.26, wspace=0.04, bottom=0.11, top=0.91)
    plt.savefig(FIG / "fig05_lk_params.png", bbox_inches="tight")
    plt.close()

    # ------------------------------------------------------------------
    # 12. 图 6  可视化参数：箭头放大倍数与采样间隔
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(2, 3, figsize=(11.0, 6.8), dpi=200)
    lk_peak = kf["lk"]
    for ax, sc in zip(axes[0], [0.6, 1.2, 2.4]):
        quiver_mag(ax, frames[i], lk_peak, step=24, scale=sc, vmax=30.0, min_mag=0.8, width=0.0020)
    axes[0, 0].set_title("(a) 放大倍数 0.6（箭头过短）", fontsize=12)
    axes[0, 1].set_title("(b) 放大倍数 1.2（适中）", fontsize=12)
    axes[0, 2].set_title("(c) 放大倍数 2.4（箭头过长）", fontsize=12)
    for ax, stp in zip(axes[1], [40, 20, 10]):
        quiver_mag(ax, frames[i], lk_peak, step=stp, scale=1.2, vmax=30.0, min_mag=0.8, width=0.0015 if stp == 10 else 0.0020)
    axes[1, 0].set_title("(d) 采样间隔 40（过稀）", fontsize=12)
    axes[1, 1].set_title("(e) 采样间隔 20（适中）", fontsize=12)
    axes[1, 2].set_title("(f) 采样间隔 10（过密）", fontsize=12)
    add_colorbar(fig, 30.0, "位移幅值 / (px·帧$^{-1}$)", rect=(0.30, 0.045, 0.40, 0.021))
    plt.subplots_adjust(hspace=0.24, wspace=0.04, bottom=0.11, top=0.92)
    plt.savefig(FIG / "fig06_vis_params.png", bbox_inches="tight")
    plt.close()

    # ------------------------------------------------------------------
    # 13. 图 7  Farneback 迭代次数与 HS 平滑系数
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(2, 3, figsize=(11.0, 6.6), dpi=200)
    for ax, it in zip(axes[0], [1, 3, 5]):
        mag_overlay(ax, frames[i], fb_flows[it], vmax=12.0)
    axes[0, 0].set_title("(a) Farneback 迭代 1 次", fontsize=12)
    axes[0, 1].set_title("(b) Farneback 迭代 3 次（基准）", fontsize=12)
    axes[0, 2].set_title("(c) Farneback 迭代 5 次", fontsize=12)
    for ax, al in zip(axes[1], [0.02, 0.1, 0.5]):
        mag_overlay(ax, frames[i], hs_flows[al], vmax=12.0)
    axes[1, 0].set_title("(d) HS $\\alpha$ = 0.02（平滑不足）", fontsize=12)
    axes[1, 1].set_title("(e) HS $\\alpha$ = 0.1（基准）", fontsize=12)
    axes[1, 2].set_title("(f) HS $\\alpha$ = 0.5（过度平滑）", fontsize=12)
    add_colorbar(fig, 12.0, "位移幅值 / (px·帧$^{-1}$)", rect=(0.30, 0.045, 0.40, 0.021))
    plt.subplots_adjust(hspace=0.24, wspace=0.04, bottom=0.11, top=0.92)
    plt.savefig(FIG / "fig07_fb_hs_params.png", bbox_inches="tight")
    plt.close()

    # ------------------------------------------------------------------
    # 14. 图 8  稀疏 LK 长轨迹（第1帧→第25帧）
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(11.0, 7.9), dpi=200)
    ax.imshow(cv2.cvtColor(frames[24], cv2.COLOR_BGR2RGB))
    p95 = np.nanpercentile(disp_total, 95)
    for k in range(len(p_init)):
        if alive[k]:
            col = plt.cm.jet(np.clip(disp_total[k] / p95, 0, 1))
            ax.plot(traj[:, k, 0], traj[:, k, 1], "-", color=col, lw=1.9, alpha=0.95)
            ax.plot(traj[0, k, 0], traj[0, k, 1], "o", color=col, ms=3.8)
            ax.plot(traj[-1, k, 0], traj[-1, k, 1], "s", color=col, ms=3.8)
    ax.set_xlim(0, w); ax.set_ylim(h, 0)
    ax.set_xticks([]); ax.set_yticks([])
    sm = ScalarMappable(norm=Normalize(0, p95), cmap=colormaps["jet"]); sm.set_array([])
    cb = fig.colorbar(sm, ax=ax, fraction=0.035, pad=0.02)
    cb.set_label("第1帧→第25帧累计位移 / 像素", fontsize=11)
    ax.text(20, 44, f"初始角点 {len(p_init)} 个，成功跟踪 {int(alive.sum())} 个（前后向误差 < 1 px）",
            color="white", fontsize=11.5, bbox=dict(facecolor="black", alpha=0.55, edgecolor="none", pad=4))
    ax.text(20, 666, "圆圈：第1帧位置　方块：第25帧位置", color="white", fontsize=10.5,
            bbox=dict(facecolor="black", alpha=0.45, edgecolor="none", pad=3))
    plt.tight_layout()
    plt.savefig(FIG / "fig08_sparse_lk.png", bbox_inches="tight")
    plt.close()

    print("ALL DONE in", round(time.time() - t_start, 1), "s")


if __name__ == "__main__":
    main()