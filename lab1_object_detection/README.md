# 实验一：HOG 级联目标检测：代码与结果说明

本目录对应实验一、实验报告《图像处理和计算机视觉作业_智能2402李奕初8207241825.docx》。实验在 `intersection.avi`（1600×900，15 帧/秒，143 帧）上验证 HOG 级联目标检测器，并针对固定机位单骑行者场景加入 RANSAC 轨迹筛选与分段插值后处理。

## 目录结构

- `code/hog_cascade.py`：读取 MATLAB 导出的 `lowerFAR.xml`，用 NumPy 复现 HOG 积分方向直方图特征与 5 级级联推理。
- `code/run_detection.py`：对视频逐帧做多尺度滑动窗口检测，输出 MergeThreshold = 5/8/11/13 四档候选框及耗时。
- `code/postprocess_track.py`：ROI 候选筛选、RANSAC 二次运动模型、分块剔除孤立点、PCHIP 与末段线性插值，生成轨迹框与评价指标。
- `code/make_figures.py`：生成报告中的 8 张插图与标注结果视频。
- `bikeDetection/lowerFAR.xml`：课程提供的已训练 HOG 级联模型。
- `results/data/cascade_all.json`：143 帧原始检测结果、四档合并框与单帧耗时。
- `results/data/track_boxes.json`：0～103 帧输出框及来源标记（anchor / interp / extrap）。
- `results/data/metrics.json`：基线四档指标、改进后指标、逐帧 IoU 与运行耗时。
- `results/figures/fig1～fig8`：报告插图。
- `results/bike_detection_result.mp4`：检测结果可视化视频（红框为基线级联，绿框为改进轨迹，104 帧后提示目标进入遮挡区）。

## 复现方法

1. 环境：Python 3.10+，安装 `numpy`、`scipy`、`matplotlib`、`Pillow` 与 `opencv-contrib-python-headless==4.10.0.84`（与实验二光流估计使用的 OpenCV 5.1 环境相互独立）；生成视频需安装 FFmpeg 并加入 PATH。Windows 下中文字体使用系统自带微软雅黑。
2. 原始课程视频 `intersection.avi` 约 589 MiB，未放入压缩包；本仓库在 `bikeDetection/intersection.avi` 提供了由原始视频转码得到的 H.264 压缩副本（1600×900、15 帧/秒、143 帧，约 23 MiB），可直接用于运行本目录脚本。报告与 `results/` 的指标基于原始 rawvideo 计算，压缩副本重新检测可能有细微差异。
3. 依次运行（在解压后的根目录执行）：

   ```bash
   python code/run_detection.py
   python code/postprocess_track.py
   python code/make_figures.py
   ```

   第一步在纯 Python/NumPy 下耗时约 111 秒（平均 0.762 秒/帧）；后两步只需数秒。

## 主要结果（0～103 帧，IoU≥0.4 判命中）

| 方法 | 输出框数 | 命中帧 | 召回率 | 准确率 | F1 | 平均 IoU |
|---|---|---|---|---|---|---|
| 基线 MergeThreshold=13 | 348 | 38/104 | 0.365 | 0.109 | 0.168 | 0.611 |
| 时空一致性后处理 | 104 | 104/104 | 1.000 | 1.000 | 1.000 | 0.754 |

说明：真值为人工在 0、10、…、100 帧标注并按 10 帧间隔线性插值得到的骑行者主体框；第 104～142 帧目标进入树后遮挡区，不纳入定量统计。改进方法的准确率包含“单目标、每帧仅输出一条轨迹框”的场景先验，不能等同于通用多目标检测器的准确率。
