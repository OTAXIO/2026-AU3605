# AU3605_DIP_finalproject · 眼底图像预处理与异常检测

训练完成于 2026-12-14；修正定位翻转平均的半格偏移后，于 2026-12-24 用同一组权重重跑了全部下游步骤和评估。下文列出重跑结果。公开版报告位于 `report_revision_20261214/build/main.pdf`。

## A–D 分工

| 分工 | 任务 | 主要代码及结果 |
|---|---|---|
| A（第 1、2 项） | 视盘与黄斑的联合定位、五折训练和折外误差统计 | `train_a.py`、`predict.py`、`results/A/` |
| B（第 3 项） | 左右眼统一、图像对齐、颜色归一化及对照 | `align.py`、`results/B/` |
| C（第 4、5 项） | 血管分割和血管区域平滑填充；负责 DRIVE 独测、掩膜和填充对照 | `train_c.py`、`segment.py`、`repair.py`、`results/C/` |
| D（第 6 项） | 接收 C 的填充图，拟合 PCA 正常背景、做残差异常检测并评估 | `pca.py`、`results/D/` |

## 目录与脚本

| 位置 | 用途 |
|---|---|
| `reference/` | 课程资料、论文、原始眼底图和人工标注，包含 DRIVE。 |
| `data.py`、`current_run.py` | 整理原始数据和运行配置；本轮划分与编号见 `results/split.json`、`results/idrid_manifest.csv`。 |
| `run.py`、`requirements.txt` | 训练／独立评估入口及 Python 依赖。 |
| `models.py`、`prior.py`、`checkpointing.py` | 网络定义、定位先验及训练存档辅助。 |
| `figures.py`、`inspect_fit.py` | 实验图生成与 PCA 拟合检查。 |
| `results/A/` | 五折权重、训练历史、折外定位指标（`oof_metrics.csv`）。 |
| `results/B/` | 参考图、视野掩膜及空域／颜色归一化指标。 |
| `results/C/` | 血管权重 `best.pt`、阈值 `thresholds.json`、验证记录、DRIVE 逐图独测指标 `metrics.csv` 和填充对照 `repair.csv`。 |
| `results/D/` | PCA 基底和图像级异常检测评估；重点看 `evaluation_scores.csv`、`evaluation_residuals.csv`、`proxy_groups.csv`。 |
| `results/pipeline/` | 各阶段共享的逐图结果：C 输出掩膜与 `repaired.png`，D 读取填充图并生成重构与异常掩膜。本目录不划归单一成员。 |
| `results/*_status.json`、`results/*.log` | 训练与评估状态和日志；评估是否结束以 `evaluation_status.json` 为准。 |
| `report_revision_20261214/` | 当前报告的 PDF、LaTeX 源文件、插图与 `metrics_used.json`。 |
| `comparison/` | 往届参考和跨届比较；不当成本轮实验结果。 |
| `cache/`、`__pycache__/` | 中间数据及 Python 缓存，非提交文件；已有缓存可用于复跑。 |

## 本轮使用的方法

1. **A · 双中心定位**：绿色通道 CLAHE 与结构响应特征输入扩张卷积网络，预测视盘、黄斑两张热图，并用期望坐标约束定位。413 张按原图 SHA-256 分组做五折，重复图不跨折；每折训练 96 轮，使用折外预测汇总。
2. **B · 空域和颜色归一化**：以 D24 为参考，用双中心统一左右眼方向，再做缩放、旋转和平移；在视野内按通道匹配均值与标准差，直方图匹配只做对照。
3. **C · 血管分割与填充**：黑帽形态学作基线，U-Net 混合 DRIVE 开发集、Adam Hoover、HRF 训练；128×128 图块按图等量抽取，训练 64 轮。按验证 Dice 选权重、在验证集定阈值；DRIVE 20 张独测不重新调参。血管掩膜十字形膨胀一次，用 Telea（半径 3）填充。
4. **D · PCA 异常检测**：在 512×512 绿色通道和共同视野内，用 35 张正常候选图分别拟合保留血管、去除血管两套 PCA，主结果为 34 分量；另外 4 张正常图只用于 PCA 验证。残差分明暗极性处理，结合环带亮度做局部对比筛选，再做开运算并过滤小连通域，形成图像级代理分数。

## 结果与复跑

- DRIVE 独立测试 20 张：U-Net Dice 0.8068，黑帽 0.7200。
- 定位 413 张折外平均误差：视盘 17.94、黄斑 45.66 原图像素。
- IDRiD 按来源作代理标签：467 份 IDRiD（去重 459 份），另有 4 张正常验证图；AUC 分别为 0.7120 和 0.7102。不是病灶级或临床诊断结果。HRF 参与血管模型开发，不算全流程独立外测。
- 用已有权重复跑（不训练）：在项目根目录依次执行 `python data.py`、`python run.py --weights`、`python run.py --evaluate`，再用 `python figures.py` 生成插图。没有可用显存时，先设置环境变量 `CUDA_VISIBLE_DEVICES=-1` 改用 CPU。
- 从头训练：把上面的 `python run.py --weights` 换成 `python -u run.py`。
- 处理单张图像：`python predict.py --input 图像路径 --output 输出目录`，输出对齐与颜色归一化图、血管掩膜、填充图、PCA 重构和异常掩膜。需要先完成 `--weights` 步骤。


## GitHub 仓库包含什么

GitHub 仓库包含代码、依赖、文档、定位／血管分割最终权重；不包含原始眼底图、标注、课程附件、完整实验报告、逐图结果、PCA 图像基底或缓存。完整本地项目仍保留 reference/。复跑的数据获取入口及对应目录见 [数据与课程资料来源](DATA_SOURCES.md)。