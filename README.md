[README.md](https://github.com/user-attachments/files/34565727/README.md)
# NIPT 检测时点优化与女胎异常判定分析

我围绕高 BMI 孕妇 NIPT 检测时点选择与女胎染色体异常判定，整理并实现了一套数据分析流程。项目将统计建模、检测时点优化与机器学习分类结合，形成从数据清理到模型评估的完整项目作品。

## 项目亮点

- **纵向数据建模：** 将“孕周”字段标准化，结合 BMI 与 Y 染色体浓度构建线性混合效应模型，用随机截距处理同一孕妇多次检测的个体差异。
- **检测时点分析：** 基于 BMI 分组，使用 K-means 聚类和风险权重分析达标时间与检测时点，并开展检测误差敏感性分析。
- **多因素方案比较：** 使用 PCA 降维和逻辑回归等方法，结合风险与达标概率目标比较不同 BMI 区间下的时点方案。
- **女胎异常判定：** 对染色体 Z 值、GC 含量和测序质量指标进行特征处理，组合随机森林、SVM、XGBoost 与 LightGBM 等模型构建 Stacking 分类流程。
- **结果呈现：** 提供模型评估、ROC 曲线、特征重要性及误差影响图，便于查看分析过程和结果。

## 研究结果摘要

研究报告中，女胎异常判定的 Stacking 模型在所用数据划分上的 AUC 为 **0.9523**、准确率为 **0.825**；敏感度和特异度均高于 **0.81**。混合效应模型用于分析孕周、BMI 及其交互项与 Y 染色体浓度的关系。报告还对 BMI 分组下的检测时点方案和误差影响进行了比较。

这些指标对应本项目报告中的数据与实验设置，可在 `report/NIPT_optimization_study.pdf` 和 `results/figures/` 中查看。

## 项目结构

```text
├── README.md
├── requirements.txt
├── .gitignore
├── src/
│   ├── analysis_q1.py
│   ├── analysis_q2.py
│   ├── analysis_q3.py
│   └── analysis_q4.py
├── report/
│   ├── NIPT_optimization_study.pdf
│   └── female_fetus_decision_rule.txt
├── data/input/                 # 本地输入数据目录
└── results/
    ├── figures/               # 已整理的汇总结果图
    └── question1..question4/  # 脚本运行结果
```

## 环境配置

建议使用 Python 3.10 或更新版本。

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate
pip install -r requirements.txt
```

## 数据准备与运行

项目包已包含 Excel 工作簿 `data/input/source_data.xlsx`，其中有 `男胎检测数据` 和 `女胎检测数据` 两个工作表，以及报告中使用的分析字段。解压后可直接按下方步骤运行脚本。

按顺序运行：

```bash
python src/analysis_q1.py
python src/analysis_q2.py
python src/analysis_q3.py
python src/analysis_q4.py
```

第 2 问使用第 1 问生成的预处理数据；第 3、4 问分别读取工作簿中的男胎和女胎数据。各脚本将输出保存到 `results/question1/` 至 `results/question4/`。运行生成的中间 CSV 可能含逐样本信息；这些派生文件由 `.gitignore` 排除，避免重复提交。

本项目用于展示统计建模、数据分析与机器学习实践，不用于临床诊断或个体医疗决策。

## 能力展示

该项目体现了我在数据清洗、纵向统计建模、特征工程、聚类与优化、集成学习、模型评估和结果表达方面的实践能力，也展示了我将多阶段分析流程组织为可复用代码项目的能力。
