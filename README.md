# AU3605 · 课程大作业一

复现 Wang & Bai (2003) 的边界灰度聚类阈值法（DOI: 10.1016/S0167-8655(03)00037-0）。包含原创 Python 实验实现、测试及中文 LaTeX 报告文本。课程资料及包含资料图像的生成物需在本地重建。

1. 在本项目目录的上一级放置课程指定的论文 PDF 和 Canvas 附件《课程大作业一实验图像PRLetter.zip》，并确保该位置仅有一个实验图像 ZIP。代码也支持含同样七幅图的旧命名版 ZIP。
2. 在本项目目录运行 `python -m pip install -r code/requirements.txt`、`python code/test_algorithms.py`。
3. 运行 `python code/run_experiments.py --prepare`、`python code/build_report.py`，在 `report` 目录运行 `latexmk -xelatex main.tex`。

Canvas 的七幅图用于主实验。论文图版用于结果对照和补充实验。旧 ZIP 中的圆片图 `40.gif` 可选。全部计算在本地进行。
