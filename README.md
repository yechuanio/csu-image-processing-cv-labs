# 中南大学图像处理和计算机视觉课程实验

本仓库收录「图像处理和计算机视觉」课程的两份实验作业，包含实验报告（DOCX/PDF）、可复现代码、逐帧/逐项结果数据、报告插图、结果视频以及课程提供的原始输入资料。

- 专业：人工智能
- 班级：智能2402
- 姓名：李奕初
- 学号：8207241825
- 指导教师：郭璠

## 实验一览

| 实验 | 内容 | 报告 | 代码与结果压缩包 |
|---|---|---|---|
| 实验一 · 目标检测 | 基于 `lowerFAR.xml` 的 HOG 级联骑行者检测；纯 Python/NumPy 复现 HOG 积分方向直方图与 5 级级联推理，并加入 ROI 候选、RANSAC 运动轨迹筛选与分段插值后处理 | [PDF](lab1_object_detection/report/图像处理和计算机视觉作业_智能2402李奕初8207241825.pdf) / [DOCX](lab1_object_detection/report/图像处理和计算机视觉作业_智能2402李奕初8207241825.docx) | [ZIP](lab1_object_detection/package/图像处理和计算机视觉作业_智能2402李奕初8207241825.zip) |
| 实验二 · 运动估计 | 手部运动的光流估计：稠密 Lucas–Kanade、Horn–Schunck、Farneback 对比，参数扫描、前后向一致性检验与稀疏 LK 验证 | [PDF](lab2_motion_estimation/report/图像处理和计算机视觉作业_智能2402李奕初8207241825.pdf) / [DOCX](lab2_motion_estimation/report/图像处理和计算机视觉作业_智能2402李奕初8207241825.docx) | [ZIP](lab2_motion_estimation/package/图像处理和计算机视觉作业_智能2402李奕初8207241825.zip) |

> 整体提交包：[图像处理和计算机视觉作业_智能2402李奕初8207241825.zip](图像处理和计算机视觉作业_智能2402李奕初8207241825.zip)（内含两个实验文件夹及全部六项最终文件）。
>
> 报告版式：两份最终报告均为 **A4 纵向单栏**（报告1 共 12 页，报告2 共 18 页），保留老师模板封面、评阅/成绩框、个人信息表与章节结构，并已用微软 Word 2024 实开核对，Word 与 PDF 版式一致；早先的 A3 双栏版保存在 Git 历史（commit `8de8faa`）中，当前 `report/` 目录下均为 A4 版。

> 编号对应：实验一 = 报告1 = 目标检测；实验二 = 报告2 = 手部运动光流估计。两个实验使用相互独立的环境：实验一（目标检测）使用 `opencv-contrib-python-headless==4.10.0.84`，实验二（光流估计）使用 OpenCV 5.1（headless）；报告中的环境描述分别对应各自实验，复现时请分开建环境。

## 实验一：HOG 级联目标检测

- 输入视频：`lab1_object_detection/bikeDetection/intersection.avi`，1600×900，15 帧/秒，143 帧（仓库内为 H.264 压缩副本，说明见下文「大文件说明」）。
- 模型：`lab1_object_detection/bikeDetection/lowerFAR.xml`，课程提供的 5 级 HOG 级联（检测窗口 38×32，299 个 HOG 特征，335 个树桩弱分类器，各级弱分类器数 24/47/73/100/91）。
- 方法：`code/hog_cascade.py` 用 NumPy 复现 HOG 积分方向直方图特征与级联推理；`code/run_detection.py` 逐帧多尺度滑动窗口检测；`code/postprocess_track.py` 做 ROI 候选、RANSAC 二次运动模型、分块剔除孤立点、PCHIP 与末段线性插值；`code/make_figures.py` 生成插图和标注视频。
- 结果（0～103 帧，IoU≥0.4 判命中，真值为人工标注并按 10 帧间隔线性插值）：

| 方法 | 输出框数 | 命中帧 | 召回率 | 准确率 | F1 | 平均 IoU |
|---|---:|---:|---:|---:|---:|---:|
| 基线 MergeThreshold=13 | 348 | 38/104 | 0.365 | 0.109 | 0.168 | 0.611 |
| 时空一致性后处理 | 104 | 104/104 | 1.000 | 1.000 | 1.000 | 0.754（最小 0.602） |

说明：改进方法利用了「固定机位、单骑行者、每帧输出一条轨迹框」的场景先验，其准确率不等同于通用多目标检测器的准确率；第 104～142 帧目标进入树后遮挡区，不纳入定量统计。

复现命令：

```bash
cd lab1_object_detection
python code/run_detection.py
python code/postprocess_track.py
python code/make_figures.py
```

环境：Python 3.10+，`numpy`、`scipy`、`matplotlib`、`Pillow`、`opencv-contrib-python-headless==4.10.0.84`（需要能读取 rawvideo AVI 并提供 `groupRectangles` 的 OpenCV 4.10）；生成结果视频需 FFmpeg。详细说明见 [`lab1_object_detection/README.md`](lab1_object_detection/README.md)。

## 实验二：手部运动光流估计

- 输入视频：`lab2_motion_estimation/opticalFlow/thumb.avi`，981×678，30 帧/秒，51 帧（MJPEG）。
- 主要方法：稠密 Lucas–Kanade、Horn–Schunck、Farneback 光流；LK 迭代次数/金字塔层数/窗口/阈值、HS 平滑系数/迭代次数、Farneback 参数扫描；前后向一致性检验；稀疏 LK 跟踪验证。
- 目录结构：
  - `code/flowlib.py`、`code/run_experiment.py`：算法与实验脚本。
  - `results/data/`：13 个 CSV/JSON 数据文件（方法对比、参数扫描、前后向一致性、稀疏轨迹统计、视频信息等）。
  - `results/figures/`：报告插图 `fig01`～`fig08`。
  - `opticalFlow/`：课程原始 MATLAB 脚本 `opticalFlowHand.m` 与输入视频 `thumb.avi`。
  - `report/`：最终实验报告 DOCX 与导出的 PDF。
  - `package/`：原始提交的代码与结果压缩包。
  - `template/`：课程原始空白报告模板（保留老师原文件名）。

复现命令（仓库内的 `code/run_experiment.py` 已把视频路径改为相对路径；原始 ZIP 中的脚本仍保留提交时的路径）：

```bash
cd lab2_motion_estimation
python code/run_experiment.py
```

环境：Python 3.13，OpenCV 5.1（headless），`numpy`、`pandas`、`matplotlib`；与实验一（目标检测）使用的 OpenCV 4.10.0.84 环境相互独立。

## 大文件说明

- 原始课程视频为 rawvideo（1600×900，15 帧/秒，143 帧，约 589 MiB），超过 GitHub 普通 Git 单文件 100 MiB 限制，无法直接纳入仓库。仓库中的 `lab1_object_detection/bikeDetection/intersection.avi` 是由原始视频转码得到的 H.264 压缩副本（CRF 12，保持 1600×900、15 帧/秒、143 帧，约 23 MiB），便于查看与复现实验流程。
- 报告中的定量指标与 `results/data/` 中的结果均由课程提供的原始 rawvideo 计算得到；由于 H.264 压缩，直接在压缩副本上重新运行检测得到的逐帧候选框可能与原始结果存在细微差异，但不影响对已保存结果和代码的查阅。
- 桌面原始压缩包 `目标检测实验作业.rar`、`运动估计实验作业.rar` 为课程资料的重复打包，未纳入仓库；原始模型、MATLAB 脚本、输入视频的可分发副本和空白模板已分别放入对应实验目录。
- 两个 `package/` 目录保留提交时的「代码与结果」ZIP；目标检测 ZIP 内的 README 已同步为《图像处理和计算机视觉作业_智能2402李奕初8207241825.docx》，代码与结果数据未改动。

## 仓库结构

```text
.
├── lab1_object_detection/       # 实验一：HOG 级联目标检测（报告1）
│   ├── code/                    # HOG 级联、检测、后处理与绘图脚本
│   ├── results/                 # 检测数据、评价指标、插图与结果视频
│   ├── bikeDetection/           # 模型、MATLAB 工程与输入视频压缩副本
│   ├── report/                  # 报告1 DOCX + PDF
│   ├── package/                 # 代码与结果 ZIP
│   └── template/                # 课程原始空白报告模板（旧课程名，仅存档）
└── lab2_motion_estimation/      # 实验二：手部运动光流估计（报告2）
    ├── code/                    # 光流算法与实验脚本
    ├── results/                 # 数据 CSV/JSON 与报告插图
    ├── opticalFlow/             # 原始 MATLAB 脚本与输入视频 thumb.avi
    ├── report/                  # 报告2 DOCX + PDF
    ├── package/                 # 原始代码与结果 ZIP
    └── template/                # 课程原始空白报告模板（旧课程名，仅存档）
```