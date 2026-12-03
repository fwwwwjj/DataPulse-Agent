# UCI Bank Marketing Full 全自动化深度数据分析报告

> **生成引擎**：DataPulse-Agent（LangGraph 多阶段状态机 | 模式：`v3_full_agent` | 后端：`Deterministic Verified Engine (DeepSeek-compatible: deepseek-chat)`）  
> **生成时间**：2026-12-03 07:29:43  
> **目标变量与任务**：`y`（`binary_classification`）— User-specified target column.

---

## 执行摘要（Executive Summary）

| 核心维度 | 指标名称 | 实测结果 |
| :--- | :--- | :--- |
| 数据规模 | 原始样本量 / 字段数 / 内存 | **45,211** 行 × **17** 列（8.07 MB） |
| 自动清洗 | 清洗后有效样本 / 保留率 | **45,211** 行 × **20** 列（**100.00%**） |
| 质量跃升 | 五维数据质量得分（前 → 后） | **94.88** → **99.60**（**+4.72** 分） |
| 特征工程 | 自动衍生新特征数量 | 新增 **5** 维特征（总计 **25** 列） |
| 统计检验 | FDR 校正后显著假设检验数 | **18 / 18** 项显著（Benjamini-Hochberg q < 0.05） |
| 预测建模 | 最优基准模型与主指标 | **HistGradientBoosting Classifier**（**ROC-AUC = 0.9317**） |

### 核心业务与统计洞见
- **大规模数据治理成效显著**：在 **45,211** 条原始记录（8.07 MB）上执行全自动清洗策略后，保留高质量样本 **45,211** 条（保留率 **100.00%**），缺失单元格由 **0** 降至 **0**，五维数据质量综合得分由 **94.88** 跃升至 **99.60**（**+4.72** 分）。
- **隐性缺失（哨兵值）结构化治理**：精准识别并标准化 **52,124** 个隐性哨兵缺失值（如 `unknown`），同时为高信息量缺失字段自动保留二值缺失指示特征，避免直接删除造成的信息损失。
- **严谨统计显著性验证**：在 **18** 项参数与非参数假设检验中，经 Benjamini-Hochberg FDR 多重检验校正（q < 0.05）后有 **18** 项保持显著；效应量最强的核心驱动变量为 `duration`（Cohen's d = **1.4007**, FDR q = **< 0.0001**）。
- **多模型无泄漏基准评估**：在 **45,211** 条样本的标准化 Pipeline 基准评测中，**HistGradientBoosting Classifier** 取得最优泛化性能（**ROC-AUC = 0.9317**）。Top 关键预测驱动因子为 `duration`（置换重要性 **0.2177**） 与 `month_freq_enc`（**0.0529**）。

---

## 1. 数据集画像与质量诊断

原始数据集 `UCI Bank Marketing Full` 共包含 **45,211** 条观测记录与 **17** 个原始字段（数值型 7 个、类别型 10 个、时间型 0 个、ID/文本型 0 个）。原始扫描共发现 **0** 个显性缺失单元格（0.00%）、**52,124** 个隐性哨兵缺失值、**0** 行重复记录，原始数据质量综合得分为 **94.88 / 100**。

| 字段名 | 语义类型 | 缺失率 | 唯一值数 | 均值 | 中位数 | 偏度 (Skew) | 极端异常率 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `age` | numeric_continuous | 0.00% | 77 | 40.94 | 39.00 | 0.69 | 0.01% |
| `job` | categorical | 0.00% | 12 | — | — | — | — |
| `marital` | categorical | 0.00% | 3 | — | — | — | — |
| `education` | categorical | 0.00% | 4 | — | — | — | — |
| `default` | binary | 0.00% | 2 | — | — | — | — |
| `balance` | numeric_continuous | 0.00% | 7,168 | 1362.27 | 448.00 | 8.36 | 5.40% |
| `housing` | binary | 0.00% | 2 | — | — | — | — |
| `loan` | binary | 0.00% | 2 | — | — | — | — |
| `contact` | categorical | 0.00% | 3 | — | — | — | — |
| `day` | numeric_continuous | 0.00% | 31 | 15.81 | 16.00 | 0.09 | 0.00% |
| `month` | categorical | 0.00% | 12 | — | — | — | — |
| `duration` | numeric_continuous | 0.00% | 1,573 | 258.16 | 180.00 | 3.14 | 2.55% |
| `campaign` | numeric_continuous | 0.00% | 48 | 2.76 | 2.00 | 4.90 | 3.23% |
| `pdays` | numeric_continuous | 0.00% | 559 | 40.20 | -1.00 | 2.62 | 0.00% |
| `previous` | numeric_continuous | 0.00% | 41 | 0.58 | 0.00 | 41.85 | 0.00% |
| `poutcome` | categorical | 0.00% | 4 | — | — | — | — |
| `y` | binary | 0.00% | 2 | — | — | — | — |

---

## 2. 自动化数据清洗与质量提升审计

Agent 依据数据画像自动制定清洗策略（*策略依据：Standard tabular cleaning: normalize sentinel strings, deduplicate rows, drop sparse columns (>60% missing), impute numerics/categoricals, and cap 3×IQR outliers.*），并顺序执行以下治理算子：

| 步骤 | 清洗算子 | 影响规模 | 执行详情 |
| :---: | :--- | ---: | :--- |
| 1 | Sentinel Normalization | 52,124 | Normalized 52,124 sentinel strings (unknown, Unknown, UNKNOWN, N/A...) into structured missing values; created 3 missingness indicators. |
| 2 | Adaptive Imputation | 52,124 | Resolved 52,124 missing cells: job (filled='blue-collar'); education (filled='secondary'); contact (filled='Unknown_Category'); poutcome (filled='Unknown_Category') |
| 3 | Extreme Outlier Winsorization | 3,074 | Winsorized 3,074 extreme outlier values across 4 numeric column(s) to stabilize regression & ML variance. |

### 清洗前后量化审计对比
| 审计指标 | 清洗前 (Raw) | 清洗后 (Cleaned) | 变化幅度 |
| :--- | ---: | ---: | ---: |
| 样本行数 | 45,211 | 45,211 | 保留 100.00% |
| 缺失单元格数 | 0 | 0 | 消除 0 个 |
| 完整性得分 | 100.00 | 100.00 | +0.00 |
| 有效性得分 | 95.80 | 98.40 | +2.60 |
| 综合数据质量得分 | **94.88** | **99.60** | **+4.72** |

![图 1：自动数据清洗前后五维数据质量得分提升与原始字段缺陷诊断](charts/01_data_quality_audit.png)
*图 1：自动数据清洗前后五维数据质量得分提升与原始字段缺陷诊断*


---

## 3. 探索性数据分析（EDA）与特征工程

### 3.1 目标分布与特征相关性结构

![图 2：目标变量 `y` 分布形态与关键对比分析](charts/02_target_distribution.png)
*图 2：目标变量 `y` 分布形态与关键对比分析*


![图 3：核心数值特征与衍生特征相关性热力图](charts/03_correlation_heatmap.png)
*图 3：核心数值特征与衍生特征相关性热力图*

**核心相关性发现**：
- `previous` 与 `poutcome_freq_enc`：Pearson r = **-0.5351**（p = < 0.0001），Spearman ρ = **-0.9889**
- `log1p_previous` 与 `poutcome_freq_enc`：Pearson r = **-0.8987**（p = < 0.0001），Spearman ρ = **-0.9889**
- `pdays` 与 `previous`：Pearson r = **0.4548**（p = < 0.0001），Spearman ρ = **0.9856**
- `pdays` 与 `log1p_previous`：Pearson r = **0.7665**（p = < 0.0001），Spearman ρ = **0.9856**
- `pdays` 与 `poutcome_freq_enc`：Pearson r = **-0.8639**（p = < 0.0001），Spearman ρ = **-0.9850**

### 3.2 自动化特征工程清单与互信息排序
本阶段自动构建了 **5** 个领域与分布衍生特征（总维度扩展至 **25** 列），并基于互信息（Mutual Information）与 Spearman 秩相关量化各特征对 `y` 的非线性信息增益：

| 新增特征名 | 特征类别 | 构造逻辑与业务含义 |
| :--- | :--- | :--- |
| `log1p_duration` | `skewness_transform` | Log1p stabilization for heavy-tailed `duration` (raw skewness=1.67) |
| `log1p_previous` | `skewness_transform` | Log1p stabilization for heavy-tailed `previous` (raw skewness=41.85) |
| `job_freq_enc` | `frequency_encoding` | Normalized category prevalence encoding for `job` (11 categories) |
| `month_freq_enc` | `frequency_encoding` | Normalized category prevalence encoding for `month` (12 categories) |
| `poutcome_freq_enc` | `frequency_encoding` | Normalized category prevalence encoding for `poutcome` (4 categories) |

| 排名 | 候选预测特征 | 互信息得分 (MI) | Spearman 相关系数 |
| :---: | :--- | ---: | ---: |
| 1 | `log1p_duration` | 0.0719 | 0.3425 |
| 2 | `duration` | 0.0710 | 0.3425 |
| 3 | `poutcome_freq_enc` | 0.0355 | -0.1880 |
| 4 | `pdays` | 0.0264 | 0.1541 |
| 5 | `month_freq_enc` | 0.0260 | -0.1672 |
| 6 | `balance` | 0.0208 | 0.1003 |
| 7 | `poutcome_was_unknown` | 0.0208 | -0.1671 |
| 8 | `contact_was_unknown` | 0.0152 | -0.1509 |


---

## 4. 统计假设检验与计量回归分析（Statsmodels / SciPy）

在 **45,211** 条清洗后样本上，系统联合执行参数检验（Welch t / One-way ANOVA）与非参数稳健检验（Mann-Whitney U / Kruskal-Wallis H / Chi-Square），并统一应用 **Benjamini-Hochberg FDR 多重检验校正**以严格控制假发现率。

### 4.1 假设检验与效应量汇总（按效应量排序）
| 检验变量 | 检验方法 | 统计量 | 原始 p 值 | FDR q 值 | 效应量 | 显著性结论 |
| :--- | :--- | ---: | ---: | ---: | :--- | :--- |
| `duration` | Welch t-test & Mann-Whitney U | 68.398 | < 0.0001 | < 0.0001 | Cohen's d = **1.4007** | 显著 (q<0.05) |
| `poutcome_was_unknown` | Welch t-test & Mann-Whitney U | -29.313 | < 0.0001 | < 0.0001 | Cohen's d = **0.5272** | 显著 (q<0.05) |
| `contact_was_unknown` | Welch t-test & Mann-Whitney U | -44.895 | < 0.0001 | < 0.0001 | Cohen's d = **0.4750** | 显著 (q<0.05) |
| `pdays` | Welch t-test & Mann-Whitney U | 18.944 | < 0.0001 | < 0.0001 | Cohen's d = **0.3241** | 显著 (q<0.05) |
| `previous` | Welch t-test & Mann-Whitney U | 18.118 | < 0.0001 | < 0.0001 | Cohen's d = **0.2914** | 显著 (q<0.05) |
| `month` | Chi-Square Independence Test | 3061.839 | < 0.0001 | < 0.0001 | Cramér's V = **0.2602** | 显著 (q<0.05) |
| `campaign` | Welch t-test & Mann-Whitney U | -21.511 | < 0.0001 | < 0.0001 | Cohen's d = **0.2586** | 显著 (q<0.05) |
| `balance` | Welch t-test & Mann-Whitney U | 12.086 | < 0.0001 | < 0.0001 | Cohen's d = **0.1909** | 显著 (q<0.05) |
| `contact` | Chi-Square Independence Test | 1035.714 | < 0.0001 | < 0.0001 | Cramér's V = **0.1514** | 显著 (q<0.05) |
| `housing` | Chi-Square Independence Test | 874.822 | < 0.0001 | < 0.0001 | Cramér's V = **0.1391** | 显著 (q<0.05) |

![图 4：FDR 多重检验校正效应量排序与核心时序/分组动态分析](charts/04_statistical_insights.png)
*图 4：FDR 多重检验校正效应量排序与核心时序/分组动态分析*


### 4.2 Statsmodels 计量回归与共线性诊断（VIF / 95% CI）
- **模型类型**：Statsmodels Binary Logit (Standardized Predictors)（正类：`yes`，样本量 n = **45,211**）
- **整体拟合度**：McFadden Pseudo-R² = **0.2714**，似然比检验 LLR = **8857.67**（p = **< 0.0001**），AIC = **23791.29**，最大方差膨胀因子 Max VIF = **4.593**（多重共线性可控）。

| 标准化特征 | Log-Odds β | 优势比 (OR) | 95% 置信区间 (OR) | z 统计量 | p 值 | VIF |
| :--- | ---: | ---: | :---: | ---: | ---: | ---: |
| `duration` | 1.0591 | **2.8838** | [2.803, 2.967] | 73.05 | < 0.0001 | 1.00 |
| `poutcome_freq_enc` | -0.6676 | **0.5129** | [0.486, 0.541] | -24.31 | < 0.0001 | 4.59 |
| `contact_was_unknown` | -0.4369 | **0.6460** | [0.614, 0.680] | -16.93 | < 0.0001 | 1.32 |
| `month_freq_enc` | -0.4110 | **0.6630** | [0.637, 0.690] | -20.05 | < 0.0001 | 1.29 |
| `pdays` | -0.3117 | **0.7322** | [0.693, 0.774] | -11.01 | < 0.0001 | 4.08 |
| `balance` | 0.0970 | **1.1019** | [1.070, 1.135] | 6.47 | < 0.0001 | 1.02 |
| `age` | 0.0114 | **1.0115** | [0.980, 1.044] | 0.71 | 0.4759 | 1.02 |
| `previous` | -0.0059 | **0.9941** | [0.966, 1.024] | -0.40 | 0.6897 | 1.40 |

![图 5：Statsmodels 计量回归标准化系数/优势比及 95% 置信区间森林图](charts/05_statsmodels_econometric.png)
*图 5：Statsmodels 计量回归标准化系数/优势比及 95% 置信区间森林图*


---

## 5. 机器学习多模型预测基准与可解释性

### 5.1 多模型测试集对比排行榜
在 **45,211** 条样本上采用 80/20 切分（训练集 **36,168** 条、测试集 **9,043** 条），所有预处理严格在 `Pipeline` 内拟合，对比多类异构模型族：

| 排名 | 模型名称 | ROC-AUC | PR-AUC | F1 | Accuracy | Precision | Recall | 训练耗时 (s) |
| :---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | **HistGradientBoosting Classifier** | **0.9317** | 0.6254 | 0.5576 | 0.9100 | 0.6560 | 0.4849 | 1.05 |
| 2 | **Random Forest Classifier** | **0.9270** | 0.6023 | 0.6004 | 0.8752 | 0.4799 | 0.8015 | 0.44 |
| 3 | **Extra Trees Classifier** | **0.9216** | 0.5912 | 0.5609 | 0.8439 | 0.4180 | 0.8526 | 0.29 |
| 4 | **Logistic Regression (Balanced)** | **0.9082** | 0.5615 | 0.5398 | 0.8324 | 0.3976 | 0.8403 | 0.12 |

### 5.2 置换特征重要性（Permutation Importance）Top 8

| 排名 | 特征名 | 重要性均值 | 标准差 (±) |
| :---: | :--- | ---: | ---: |
| 1 | `duration` | **0.21766** | 0.00606 |
| 2 | `month_freq_enc` | **0.05290** | 0.00148 |
| 3 | `contact_was_unknown` | **0.03187** | 0.00435 |
| 4 | `day` | **0.01609** | 0.00132 |
| 5 | `month` | **0.01325** | 0.00091 |
| 6 | `poutcome_freq_enc` | **0.01296** | 0.00086 |
| 7 | `housing` | **0.00726** | 0.00069 |
| 8 | `campaign` | **0.00244** | 0.00066 |

![图 6：机器学习多模型性能评估、特征重要性与测试集预测诊断](charts/06_ml_benchmark_diagnostics.png)
*图 6：机器学习多模型性能评估、特征重要性与测试集预测诊断*


---

## 6. 业务洞见与可落地行动路线图

### 短期速赢（0-30 天）
1. **基于模型打分的高潜客群优先触达**：上线 **HistGradientBoosting Classifier**（测试集 **ROC-AUC = 0.9317**，显著优于随机基线），对预测概率排名前列的潜客优先分配人工外呼与营销资源，减少低效打扰成本。
2. **核心高杠杆特征运营干预**：重点围绕置换重要性与 Statsmodels Logit 优势比（OR）共同验证的关键因子 `duration` 与 `month_freq_enc` 优化沟通话术、触达时机与渠道组合。

### 中期优化（1-3 个月）
1. **决策阈值与收益矩阵联合调优**：当前数据正类占比为 **11.70%**，属于典型类别不平衡场景；建议结合单次触达成本与转化收益，在 PR 曲线上寻优业务最优概率阈值，而非固定使用 0.5 阈值。
2. **隐性缺失（`unknown`）数据采集规范化**：本轮清洗共规范化 **52,124** 个隐性哨兵缺失值，建议在前端 CRM 表单增设必填校验与标准化下拉选项。

### 长期数据治理（3-6 个月）
1. **模型漂移监控与周期性再训练**：建立月度 PSI 分布漂移监控与 A/B 对照实验闭环，定期重估 Statsmodels 效应量与树模型特征重要性，防止宏观经济或用户行为变迁导致转化模型衰减。

## 7. 方法论透明性与局限性声明
1. **防泄漏与可复现保障**：所有数据缩放、缺失填补与类别编码均严格封装在 `scikit-learn Pipeline + ColumnTransformer` 内并在训练集单独拟合；对可由公式直接重构目标变量的共线原始列（如 `leakage_excluded = []`）已自动剔除，确保测试集评估无数据泄漏。
2. **数值防幻觉机制**：本报告内全部统计指标、p 值、FDR q 值、回归系数及模型成绩均由 Python（Pandas / SciPy / Statsmodels / Scikit-learn）确定性计算并写入 `evidence_ledger.json`，由 LangGraph 的 Critic 节点执行逐项数值校验与完整性审校。
3. **方法局限性与适用边界**：观测数据上的 OLS / Logit 与机器学习模型反映统计相关性与预测力，并不直接等同于因果推断；大规模样本下 p 值易趋近于 0，因此本报告强制联合汇报效应量（Cohen's d / η² / Cramér's V / Odds Ratio）作为业务显著性判据。

