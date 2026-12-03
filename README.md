# DataPulse-Agent：AI 驱动的大规模数据分析代理

> 《大模型原理与技术》（2026 秋季学期）方向 06：数据处理及统计（`06-Data-Processing`）综合作业  
> **团队成员**：`SZ2608016` 樊伟杰、`SZ2608026` 王宏远  
> **核心技术栈**：`LangGraph` · `DeepSeek API (deepseek-chat / deepseek-reasoner)` · `Pandas` · `SciPy` · `Statsmodels` · `Scikit-learn` · `Matplotlib/Seaborn` · `Streamlit` · `ReportLab`

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-1B4F72.svg)](https://www.python.org/)
[![LangGraph](https://img.shields.io/badge/Agent-LangGraph-17A589.svg)](https://github.com/langchain-ai/langgraph)
[![DeepSeek](https://img.shields.io/badge/LLM-DeepSeek-2E86C1.svg)](https://api.deepseek.com)
[![License: MIT](https://img.shields.io/badge/License-MIT-D4AC0D.svg)](LICENSE)

---

## 一、项目简介与核心创新

**DataPulse-Agent** 是一个面向大规模真实表格数据的全自动化 AI 数据分析代理。用户上传任意 CSV / Parquet / Excel 文件后，系统通过 **LangGraph 9 节点有状态工作流** 自动完成从原始数据扫描到出版级 **Markdown + 中文 PDF** 深度洞见报告的全流程闭环：

1. **LangGraph 多阶段状态机 + 条件反思回边**：将数据分析解耦为 `数据画像 → 策略规划与自动清洗 → 自动化特征工程 → Statsmodels/SciPy 严谨统计检验 → 无泄漏多模型基准建模 → 出版级图表绘制 → Evidence Ledger 报告撰写 ↔ Critic 数值防幻觉审校 → Markdown/PDF 导出`。
2. **DeepSeek 原生接入 + 离线核验双模式**：原生兼容 DeepSeek OpenAI 接口（支持 `deepseek-chat` 与 `deepseek-reasoner`），用于制定 JSON 清洗策略与撰写高层商业洞见；当未配置 `DEEPSEEK_API_KEY` 时无缝回退至确定性核验引擎，保证助教与审阅者**零门槛、零成本一键复现**。
3. **数值防幻觉机制（Verified Evidence Ledger + Critic Guard）**：所有指标、p 值、FDR q 值、回归系数、置信区间与模型成绩全部由 Python 确定性计算并写入 `evidence_ledger.json`；Critic 节点通过正则与精度容差逐项核验报告中引用的每个数字，在注入虚构数字的压力测试中实现 **100% 拦截**，并触发 LangGraph 条件回边自动修订。
4. **统计与机器学习双重严谨性**：
   - 联合执行参数与非参数假设检验（Welch t / Mann-Whitney U / One-way ANOVA / Kruskal-Wallis H / Chi-Square），统一施加 **Benjamini-Hochberg FDR 多重检验校正**并强制汇报效应量（Cohen's d / η² / Cramér's V）；
   - 集成 **Statsmodels OLS（HC3 异方差稳健标准误 + VIF）** 与 **Binary Logit（标准化优势比 OR + 95% 置信区间 + VIF）**；
   - 所有预处理封装于 `scikit-learn Pipeline + ColumnTransformer` 内，自动识别并剔除共线泄漏特征（如构造 `TotalAmount = Quantity × UnitPrice` 时自动排除 `Quantity`/`UnitPrice`）。

---

## 二、系统架构

```mermaid
flowchart TD
    A([上传 CSV / Parquet / Excel]) --> B[1. profile_data<br/>大规模画像 & 任务/目标自动推断]
    B -->|v1_baseline| H
    B -->|v2 / v3| C[2. plan_and_clean<br/>DeepSeek 清洗策略规划 & 五维质量评分]
    C --> D[3. engineer_features<br/>时序/对数/频次/RFM 衍生特征 & 互信息排序]
    D --> E[4. statistical_analysis<br/>SciPy 检验 + BH-FDR + Statsmodels OLS/Logit]
    E --> F[5. ml_modeling<br/>无泄漏 Pipeline 多模型对比 & 置换重要性]
    F --> G[6. generate_visualizations<br/>6 张 200-DPI 出版级中文字体图表]
    G --> H[7. write_report<br/>Evidence Ledger + DeepSeek 报告撰写]
    H -->|v1 / v2| J
    H -->|v3_full_agent| I{8. critic_verify<br/>数值防幻觉 & 统计严谨性审校}
    I -->|未通过且 rev < max| H
    I -->|通过| J[9. export_artifacts<br/>导出 report.md / report.pdf / ledger.json]
    J --> K([Streamlit Web 展示 & 一键下载])
```

---

## 三、大规模真实数据集实测结果

系统在两个不同领域的真实大规模公开数据集（UCI Machine Learning Repository）上完成全自动端到端运行与三阶段迭代（`v1 → v2 → v3`）消融评测（测试环境：本地 Apple Silicon M 系列 CPU，峰值内存 75–131 MB，单次全流程耗时 10–20 秒）：

### 3.1 跨领域大规模基准表现

| 数据集 | 原始规模 | 推断任务 / 目标 | 清洗后质量得分提升 | 原始未清洗 ML 基线 | v3 完整代理最优模型性能 | Critic 核验分 / 幻觉拦截 | 完整示例报告 |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| **UCI Online Retail** | **541,909 × 8** (48 MB) | 回归 (`TotalAmount`) | 95.55 → **98.52** (+2.97) | R² = 0.0089 | **Random Forest R² = 0.3657** (**+0.3568**) | **100.0 / 100** (拦截成功) | [Markdown](outputs/online_retail/report.md) · [PDF](outputs/online_retail/report.pdf) |
| **UCI Bank Marketing Full** | **45,211 × 17** (3.7 MB) | 二分类 (`y`) | 94.88 → **99.60** (+4.72) | ROC-AUC = 0.9307 | **HistGBDT ROC-AUC = 0.9317** (+0.0010) | **100.0 / 100** (拦截成功) | [Markdown](outputs/bank_marketing/report.md) · [PDF](outputs/bank_marketing/report.pdf) |

### 3.2 三阶段迭代消融对比（`v1 → v2 → v3`）

| 迭代版本 | 核心升级 | Bank Marketing 综合分 | Online Retail 综合分 | 统计严谨度均值 | Critic 审校通过 |
| :--- | :--- | ---: | ---: | ---: | :---: |
| **`v1_baseline`** | 基础描述统计 + 单轮 Prompt | 71.27 | 75.25 | 30% | 否 |
| **`v2_tool_augmented`** | Pandas 清洗 + 特征工程 + 基础检验 + ML + 图表 | 92.21 | 88.12 | 90% | 否 |
| **`v3_full_agent`** | LangGraph 状态图 + BH-FDR/效应量 + Evidence Ledger + Critic 反思闭环 + PDF | **100.00** | **100.00** | **100%** | **是** |

![三阶段迭代消融对比](outputs/ablation/ablation_comparison.png)

---

## 四、快速开始（一键复现）

### 1. 安装依赖（推荐 Python 3.10–3.12）
```bash
git clone https://github.com/fwwwwjj/DataPulse-Agent.git
cd DataPulse-Agent

# 使用 uv（推荐）或 pip
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. 配置 DeepSeek API（可选）
```bash
cp .env.example .env
# 在 .env 中填入 DEEPSEEK_API_KEY=sk-...
# 如未配置 Key，系统将自动启用离线核验引擎，同样可完整复现全部清洗、检验、建模、图表与 PDF 报告。
```

### 3. 启动 Streamlit 交互式 Web 应用（上传任意 CSV 自动输出 Markdown/PDF）
```bash
streamlit run app.py
```
浏览器打开 `http://localhost:8501`，上传任意 CSV 文件（或直接选用内置 `sample_ecommerce.csv` / UCI 基准集），点击 **“🚀 启动全自动分析代理”** 即可实时查看 LangGraph 执行轨迹、统计检验表、高清图廊，并一键下载 `.md`、`.pdf` 与 `.json` 核验证据账本。

### 4. 命令行一键运行 & 复现大规模消融实验
```bash
# 使用仓库自带演示集快速体验（约 5 秒）
python run_cli.py --data data/sample_ecommerce.csv --name "Sample E-Commerce" --out-dir outputs/sample_demo

# 下载 UCI 两大真实大规模公开数据集（541,909 行 + 45,211 行）
python scripts/download_datasets.py

# 一键复现三阶段迭代消融基准与幻觉拦截压力测试
python benchmarks/evaluate_iterations.py

# 运行自动化单元测试与端到端集成测试
pytest -v
```

---

## 五、项目结构

```text
DataPulse-Agent/
├── app.py                              # Streamlit Web 部署界面（上传 CSV -> 实时追踪 -> 导出 MD/PDF）
├── run_cli.py                          # CLI 命令行一键运行入口
├── pyproject.toml / requirements.txt   # 完整依赖清单与项目元数据
├── .env.example                        # DeepSeek API 环境变量模板
├── scripts/
│   ├── download_datasets.py            # UCI Online Retail (541k) & Bank Marketing (45k) 自动下载脚本
│   └── generate_sample_csv.py          # 内置演示数据生成脚本
├── benchmarks/
│   └── evaluate_iterations.py          # v1/v2/v3 三阶段消融 + 原始/清洗 ML 对比 + 幻觉压力测试
├── src/datapulse/
│   ├── config.py                       # DeepSeek 配置、字体自动探测与运行参数
│   ├── state.py                        # LangGraph TypedDict 状态与 Pydantic 结构化模型
│   ├── prompts.py                      # v1/v2/v3 三代演进 Prompt 链库
│   ├── llm_client.py                   # DeepSeek (deepseek-chat / deepseek-reasoner) 封装与离线回退
│   ├── graph.py                        # LangGraph StateGraph 9 节点工作流与条件反思回边
│   ├── tools/
│   │   ├── profiler.py                 # 大规模数据画像与四维质量评分器
│   │   ├── cleaner.py                  # 自动清洗算子（去重、退单、哨兵值、填补、Winsorization）
│   │   ├── feature_engineer.py         # 时序/对数/频次/购物篮/RFM 特征工程与互信息排序
│   │   ├── stats_engine.py             # SciPy 检验 + BH-FDR + Statsmodels OLS(HC3)/Logit + VIF
│   │   ├── ml_engine.py                # 无泄漏 Sklearn Pipeline 多模型对比与置换重要性
│   │   └── visualizer.py               # 6 张 200-DPI 出版级中文字体统计可视化引擎
│   └── report/
│       ├── ledger.py                   # Verified Evidence Ledger 与防幻觉 Critic 审校器
│       ├── writer.py                   # DeepSeek / 核验双引擎结构化报告生成器
│       └── exporter.py                 # Markdown + ReportLab 中文出版级 PDF 导出器
├── tests/test_pipeline.py              # 单元与端到端自动化测试（3/3 Passed）
├── data/sample_ecommerce.csv           # 仓库自带 2,535 行演示数据（开箱即测）
└── outputs/
    ├── online_retail/                  # 541,909 行真实电商数据完整自动生成报告 (.md/.pdf/charts)
    ├── bank_marketing/                 # 45,211 行真实金融数据完整自动生成报告 (.md/.pdf/charts)
    └── ablation/                       # 消融实验 JSON 原始结果与高清对比图
```

---

## 六、团队分工

| 成员 | 学号 | 主要贡献分工 |
| :--- | :--- | :--- |
| **樊伟杰** | `SZ2608016` | LangGraph 多阶段状态机架构设计、DeepSeek API 与三代 Prompt 链工程、Evidence Ledger 与 Critic 数值防幻觉审校模块、Streamlit Web 应用部署与 GitHub 工程维护 |
| **王宏远** | `SZ2608026` | 大规模数据清洗与特征工程算子设计、SciPy/Statsmodels 计量检验与 FDR 校正引擎、Scikit-learn 无泄漏多模型基准评测、200-DPI 中文可视化与 ReportLab PDF 排版导出、双数据集消融实验分析与报告撰写 |
