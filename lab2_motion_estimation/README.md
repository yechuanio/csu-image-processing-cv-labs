# 实验二：手部运动的光流估计

本目录对应实验二、实验报告《图像处理和计算机视觉课程实验报告2_手部运动光流估计》。

## 内容

- `code/flowlib.py`：稠密 Lucas–Kanade、Horn–Schunck、Farneback 光流、前后向一致性检验与稀疏 LK 等算法实现。
- `code/run_experiment.py`：在 `thumb.avi` 上运行方法对比、参数扫描、时序一致性检验与稀疏跟踪验证，并生成数据与插图。
- `opticalFlow/thumb.avi`：输入视频（981×678，30 帧/秒，51 帧，MJPEG）。
- `opticalFlow/opticalFlowHand.m`：课程提供的原始 MATLAB 光流脚本。
- `results/data/`：方法对比、LK/HS/Farneback 参数扫描、前后向一致性、稀疏轨迹统计和视频信息等 CSV/JSON 结果。
- `results/figures/`：报告插图 `fig01`～`fig08`。
- `report/`：最终实验报告（A4 纵向单栏，DOCX 与 PDF）。
- `package/`：原始提交的《图像处理和计算机视觉作业_智能2402李奕初8207241825.zip》。
- `template/`：课程原始空白报告模板（保留老师原文件名，旧课程名仅作存档）。

## 复现

```bash
python code/run_experiment.py
```

环境：Python 3.13，OpenCV 5.1（headless），`numpy`、`pandas`、`matplotlib`；与实验一（目标检测，OpenCV 4.10.0.84）的环境相互独立。

说明：仓库内 `code/run_experiment.py` 的输入视频路径已改为相对本目录的 `opticalFlow/thumb.avi`，便于直接复现；`package/` 中的原始 ZIP 保持提交时内容不变。