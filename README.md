# AU3605 · 课程大作业一

复现 Wang & Bai (2003) 的边界灰度聚类阈值法（DOI: 10.1016/S0167-8655(03)00037-0）。包含原创 Python 实验实现、测试及中文 LaTeX 报告文本。课程资料及包含资料图像的生成物需在本地重建。

1. 在本项目目录的上一级放置从课程获取的指定论文 PDF 和唯一的实验图像 ZIP，保留原文件名；本项目不分发课程原件。
2. 在本项目目录运行 `python -m pip install -r code/requirements.txt`、`python code/test_algorithms.py`。
3. 运行 `python code/run_experiments.py --prepare`、`python code/build_report.py`，在 `report` 目录运行 `latexmk -xelatex main.tex`。

代码分别记录课程图像和论文图版输入；原文分割图仅用于对照。全部计算在本地进行。
