# UCI Online Retail 全自动化深度数据分析报告

> **生成引擎**：DataPulse-Agent（LangGraph 多阶段状态机 | 模式：`v3_full_agent` | 后端：`Deterministic Verified Engine (DeepSeek-compatible: deepseek-chat)`）  
> **生成时间**：2026-12-03 07:29:32  
> **目标变量与任务**：`TotalAmount`（`regression`）— Detected e-commerce transaction schema (Quantity × UnitPrice); derived `TotalAmount` as primary revenue regression target.

---

## 执行摘要（Executive Summary）

| 核心维度 | 指标名称 | 实测结果 |
| :--- | :--- | :--- |
| 数据规模 | 原始样本量 / 字段数 / 内存 | **541,909** 行 × **8** 列（69.34 MB） |
| 自动清洗 | 清洗后有效样本 / 保留率 | **524,878** 行 × **10** 列（**96.86%**） |
| 质量跃升 | 五维数据质量得分（前 → 后） | **95.55** → **98.52**（**+2.97** 分） |
| 特征工程 | 自动衍生新特征数量 | 新增 **9** 维特征（总计 **19** 列） |
| 统计检验 | FDR 校正后显著假设检验数 | **5 / 5** 项显著（Benjamini-Hochberg q < 0.05） |
| 预测建模 | 最优基准模型与主指标 | **Random Forest Regressor**（**R2 = 0.3657**） |

### 核心业务与统计洞见
- **大规模数据治理成效显著**：在 **541,909** 条原始记录（69.34 MB）上执行全自动清洗策略后，保留高质量样本 **524,878** 条（保留率 **96.86%**），缺失单元格由 **136,534** 降至 **0**，五维数据质量综合得分由 **95.55** 跃升至 **98.52**（**+2.97** 分）。
- **商业交易脏数据精准识别**：自动检出并剔除 **9,251** 条退单/冲销记录、**2,512** 条非正数量或单价异常记录以及 **5,268** 条完全重复记录，并基于有效交易构建核心营收回归目标 `TotalAmount`。
- **严谨统计显著性验证**：在 **5** 项参数与非参数假设检验中，经 Benjamini-Hochberg FDR 多重检验校正（q < 0.05）后有 **5** 项保持显著；效应量最强的核心驱动变量为 `is_domestic_market`（Cohen's d = **0.5407**, FDR q = **< 0.0001**）。
- **多模型无泄漏基准评估**：在 **80,000** 条样本的标准化 Pipeline 基准评测中，**Random Forest Regressor** 取得最优泛化性能（**R2 = 0.3657**）。Top 关键预测驱动因子为 `customer_tx_frequency`（置换重要性 **0.3051**） 与 `log1p_invoice_line_count`（**0.1946**）。
- **帕累托高价值客群集中效应**：在 **4,338** 名已识别活跃客户中，头部 20% 高价值客户贡献了高达 **71.59%** 的累计营收，客户消费中位金额为 **657.19**，均值达 **1794.38**，呈现典型的重尾高净值客户分层结构。

---

## 1. 数据集画像与质量诊断

原始数据集 `UCI Online Retail` 共包含 **541,909** 条观测记录与 **8** 个原始字段（数值型 2 个、类别型 1 个、时间型 1 个、ID/文本型 4 个）。原始扫描共发现 **136,534** 个显性缺失单元格（3.15%）、**47** 个隐性哨兵缺失值、**5,268** 行重复记录，原始数据质量综合得分为 **95.55 / 100**。

| 字段名 | 语义类型 | 缺失率 | 唯一值数 | 均值 | 中位数 | 偏度 (Skew) | 极端异常率 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `InvoiceNo` | id_or_text | 0.00% | 25,900 | — | — | — | — |
| `StockCode` | id_or_text | 0.00% | 4,070 | — | — | — | — |
| `Description` | id_or_text | 0.27% | 4,223 | — | — | — | — |
| `Quantity` | numeric_continuous | 0.00% | 722 | 9.55 | 3.00 | -0.26 | 4.06% |
| `InvoiceDate` | datetime | 0.00% | 23,260 | — | — | — | — |
| `UnitPrice` | numeric_continuous | 0.00% | 1,630 | 4.61 | 2.08 | 186.51 | 2.37% |
| `CustomerID` | id_or_text | 24.93% | 4,372 | 15287.69 | 15152.00 | 0.03 | 0.00% |
| `Country` | categorical | 0.00% | 38 | — | — | — | — |

---

## 2. 自动化数据清洗与质量提升审计

Agent 依据数据画像自动制定清洗策略（*策略依据：E-commerce transactional data detected: filter cancelled ('C') invoices, non-positive quantities/prices, exact duplicates, and extreme wholesale outliers via Winsorization.*），并顺序执行以下治理算子：

| 步骤 | 清洗算子 | 影响规模 | 执行详情 |
| :---: | :--- | ---: | :--- |
| 1 | Sentinel Normalization | 47 | Normalized 47 sentinel strings (unknown, Unknown, UNKNOWN, N/A...) into structured missing values; created 0 missingness indicators. |
| 2 | Exact Deduplication | 5,268 | Removed 5,268 exact duplicate rows (0.97%). |
| 3 | Cancelled Transaction Filtering | 9,251 | Filtered 9,251 cancelled/credit-note rows (`InvoiceNo` prefixed with 'C'). |
| 4 | Invalid Quantity/Price Filtering | 2,512 | Removed 2,512 rows with non-positive `Quantity` or `UnitPrice`. |
| 5 | Derived Revenue Target | 524,878 | Constructed `TotalAmount = Quantity × UnitPrice` on valid transactions. |
| 6 | Datetime Parsing | 524,878 | Parsed 1 datetime column(s) into standard datetime64: ['InvoiceDate']. |
| 7 | Adaptive Imputation | 132,186 | Resolved 132,186 missing cells: CustomerID (tagged 132,186 anonymous IDs) |
| 8 | Extreme Outlier Winsorization | 10,280 | Winsorized 10,280 extreme outlier values across 3 numeric column(s) to stabilize regression & ML variance. |

### 清洗前后量化审计对比
| 审计指标 | 清洗前 (Raw) | 清洗后 (Cleaned) | 变化幅度 |
| :--- | ---: | ---: | ---: |
| 样本行数 | 541,909 | 524,878 | 保留 96.86% |
| 缺失单元格数 | 136,534 | 0 | 消除 136,534 个 |
| 完整性得分 | 95.28 | 100.00 | +4.72 |
| 有效性得分 | 91.92 | 94.07 | +2.15 |
| 综合数据质量得分 | **95.55** | **98.52** | **+2.97** |

![图 1：自动数据清洗前后五维数据质量得分提升与原始字段缺陷诊断](charts/01_data_quality_audit.png)
*图 1：自动数据清洗前后五维数据质量得分提升与原始字段缺陷诊断*


---

## 3. 探索性数据分析（EDA）与特征工程

### 3.1 目标分布与特征相关性结构

![图 2：目标变量 `TotalAmount` 分布形态与关键对比分析](charts/02_target_distribution.png)
*图 2：目标变量 `TotalAmount` 分布形态与关键对比分析*


![图 3：核心数值特征与衍生特征相关性热力图](charts/03_correlation_heatmap.png)
*图 3：核心数值特征与衍生特征相关性热力图*

**核心相关性发现**：
- `is_domestic_market` 与 `Country_freq_enc`：Pearson r = **1.0000**（p = < 0.0001），Spearman ρ = **0.9987**
- `invoice_line_count` 与 `customer_tx_frequency`：Pearson r = **0.6769**（p = < 0.0001），Spearman ρ = **0.6871**
- `customer_tx_frequency` 与 `log1p_invoice_line_count`：Pearson r = **0.7338**（p = < 0.0001），Spearman ρ = **0.6871**
- `InvoiceDate_dayofweek` 与 `InvoiceDate_is_weekend`：Pearson r = **0.7098**（p = < 0.0001），Spearman ρ = **0.5678**
- `TotalAmount` 与 `invoice_line_count`：Pearson r = **-0.1372**（p = < 0.0001），Spearman ρ = **-0.4157**

### 3.2 自动化特征工程清单与互信息排序
本阶段自动构建了 **9** 个领域与分布衍生特征（总维度扩展至 **19** 列），并基于互信息（Mutual Information）与 Spearman 秩相关量化各特征对 `TotalAmount` 的非线性信息增益：

| 新增特征名 | 特征类别 | 构造逻辑与业务含义 |
| :--- | :--- | :--- |
| `InvoiceDate_month` | `temporal` | Monthly seasonality extracted from `InvoiceDate` |
| `InvoiceDate_dayofweek` | `temporal` | Weekly cycle (0=Mon..6=Sun) extracted from `InvoiceDate` |
| `InvoiceDate_hour` | `temporal` | Intraday hour-of-day pattern from `InvoiceDate` |
| `InvoiceDate_is_weekend` | `temporal` | Weekend indicator from `InvoiceDate` |
| `invoice_line_count` | `behavioral_aggregation` | Number of distinct line items within the same `InvoiceNo` basket |
| `customer_tx_frequency` | `behavioral_aggregation` | Log-scaled historical transaction frequency per `CustomerID` (RFM-Frequency proxy) |
| `is_domestic_market` | `domain_indicator` | Indicator separating primary domestic market (`United Kingdom`) from international cross-border markets |
| `log1p_invoice_line_count` | `skewness_transform` | Log1p stabilization for heavy-tailed `invoice_line_count` (raw skewness=2.47) |
| `Country_freq_enc` | `frequency_encoding` | Normalized category prevalence encoding for `Country` (38 categories) |

| 排名 | 候选预测特征 | 互信息得分 (MI) | Spearman 相关系数 |
| :---: | :--- | ---: | ---: |
| 1 | `customer_tx_frequency` | 0.5422 | -0.2987 |
| 2 | `CustomerID_is_missing` | 0.3775 | -0.2508 |
| 3 | `log1p_invoice_line_count` | 0.3484 | -0.4162 |
| 4 | `invoice_line_count` | 0.3408 | -0.4162 |
| 5 | `InvoiceDate_hour` | 0.1141 | -0.2072 |
| 6 | `InvoiceDate_month` | 0.0929 | -0.0303 |
| 7 | `Country_freq_enc` | 0.0701 | -0.2326 |
| 8 | `is_domestic_market` | 0.0533 | -0.2321 |

### 3.3 客户价值 RFM 分层审计（商业领域自动触发）
- 识别有效独立客户数：**4,338**
- 客户最近一次消费间隔（Recency）中位数：**51.0** 天
- 客户累计消费金额（Monetary）：中位数 **657.19**，均值 **1794.38**
- 头部 20% 客户营收集中度（Pareto 比率）：**71.59%**


---

## 4. 统计假设检验与计量回归分析（Statsmodels / SciPy）

在 **120,000** 条清洗后样本上，系统联合执行参数检验（Welch t / One-way ANOVA）与非参数稳健检验（Mann-Whitney U / Kruskal-Wallis H / Chi-Square），并统一应用 **Benjamini-Hochberg FDR 多重检验校正**以严格控制假发现率。

### 4.1 假设检验与效应量汇总（按效应量排序）
| 检验变量 | 检验方法 | 统计量 | 原始 p 值 | FDR q 值 | 效应量 | 显著性结论 |
| :--- | :--- | ---: | ---: | ---: | :--- | :--- |
| `is_domestic_market` | Welch t-test & Mann-Whitney U | -35.517 | < 0.0001 | < 0.0001 | Cohen's d = **0.5407** | 显著 (q<0.05) |
| `CustomerID_is_missing` | Welch t-test & Mann-Whitney U | 43.588 | < 0.0001 | < 0.0001 | Cohen's d = **0.2535** | 显著 (q<0.05) |
| `InvoiceDate_is_weekend` | Welch t-test & Mann-Whitney U | 27.372 | < 0.0001 | < 0.0001 | Cohen's d = **0.1802** | 显著 (q<0.05) |
| `Country` | One-way ANOVA & Kruskal-Wallis H | 1188.941 | < 0.0001 | < 0.0001 | Eta-squared (η²) = **0.0485** | 显著 (q<0.05) |
| `InvoiceDate_dayofweek` | One-way ANOVA & Kruskal-Wallis H | 92.685 | < 0.0001 | < 0.0001 | Eta-squared (η²) = **0.0038** | 显著 (q<0.05) |

![图 4：FDR 多重检验校正效应量排序与核心时序/分组动态分析](charts/04_statistical_insights.png)
*图 4：FDR 多重检验校正效应量排序与核心时序/分组动态分析*


### 4.2 Statsmodels 计量回归与共线性诊断（VIF / 95% CI）
- **模型类型**：Statsmodels OLS (HC3 Heteroscedasticity-Robust SE)（样本量 n = **120,000**）
- **整体拟合度**：R² = **0.0468**，调整后 Adj R² = **0.0467**，F 统计量 = **794.12**（p = **< 0.0001**），AIC = **1174370.72**，最大方差膨胀因子 Max VIF = **2.045**。

| 标准化特征 | 标准化系数 β | HC3 稳健标准误 | 95% 置信区间 | t 统计量 | p 值 | VIF |
| :--- | ---: | ---: | :---: | ---: | ---: | ---: |
| `Country_freq_enc` | **-4.0431** | 0.1413 | [-4.320, -3.766] | -28.61 | < 0.0001 | 1.03 |
| `invoice_line_count` | **-2.9850** | 0.1211 | [-3.222, -2.748] | -24.64 | < 0.0001 | 2.00 |
| `InvoiceDate_is_weekend` | **-2.5446** | 0.1203 | [-2.780, -2.309] | -21.15 | < 0.0001 | 2.04 |
| `InvoiceDate_hour` | **-2.1052** | 0.1024 | [-2.306, -1.904] | -20.55 | < 0.0001 | 1.09 |
| `customer_tx_frequency` | **-1.3632** | 0.1404 | [-1.638, -1.088] | -9.71 | < 0.0001 | 1.98 |
| `InvoiceDate_month` | **0.5167** | 0.1004 | [0.320, 0.714] | 5.15 | < 0.0001 | 1.07 |
| `InvoiceDate_dayofweek` | **0.2000** | 0.1359 | [-0.066, 0.466] | 1.47 | 0.1411 | 2.02 |

![图 5：Statsmodels 计量回归标准化系数/优势比及 95% 置信区间森林图](charts/05_statsmodels_econometric.png)
*图 5：Statsmodels 计量回归标准化系数/优势比及 95% 置信区间森林图*


---

## 5. 机器学习多模型预测基准与可解释性

### 5.1 多模型测试集对比排行榜
在 **80,000** 条样本上采用 80/20 切分（训练集 **64,000** 条、测试集 **16,000** 条），所有预处理严格在 `Pipeline` 内拟合，对比多类异构模型族：

| 排名 | 模型名称 | 测试集 R² | RMSE | MAE | MAPE (%) | 训练耗时 (s) |
| :---: | :--- | ---: | ---: | ---: | ---: | ---: |
| 1 | **Random Forest Regressor** | **0.3657** | 26.3244 | 12.1369 | 187.05% | 0.99 |
| 2 | **HistGradientBoosting Regressor** | **0.3135** | 27.3848 | 12.5564 | 197.85% | 2.04 |
| 3 | **Extra Trees Regressor** | **0.3000** | 27.6527 | 12.6004 | 193.84% | 0.48 |
| 4 | **Ridge Regression** | **0.1493** | 30.4851 | 14.1677 | 233.89% | 0.05 |

### 5.2 置换特征重要性（Permutation Importance）Top 8

| 排名 | 特征名 | 重要性均值 | 标准差 (±) |
| :---: | :--- | ---: | ---: |
| 1 | `customer_tx_frequency` | **0.30513** | 0.01082 |
| 2 | `log1p_invoice_line_count` | **0.19465** | 0.00903 |
| 3 | `invoice_line_count` | **0.16993** | 0.00757 |
| 4 | `Country_freq_enc` | **0.12613** | 0.00509 |
| 5 | `InvoiceDate_month` | **0.07770** | 0.00807 |
| 6 | `InvoiceDate_hour` | **0.04510** | 0.00581 |
| 7 | `CustomerID_is_missing` | **0.03631** | 0.00808 |
| 8 | `Country` | **0.03629** | 0.00360 |

![图 6：机器学习多模型性能评估、特征重要性与测试集预测诊断](charts/06_ml_benchmark_diagnostics.png)
*图 6：机器学习多模型性能评估、特征重要性与测试集预测诊断*


---

## 6. 业务洞见与可落地行动路线图

### 短期速赢（0-30 天）
1. **高价值客群精准留存（VIP 护航）**：针对贡献 **71.59%** 营收的头部 20% 高净值客户（客户累计消费显著高于中位数 657.19），建立基于 Recency（中位数 51.0 天）的流失预警与专属复购激励策略。
2. **退单与异常订单源头治理**：原始数据包含 **9,251** 条退单冲销及 **2,512** 条异常单价/数量记录，建议在订单接入链路增设前置校验规则，阻断脏数据污染下游财务与 BI 报表。

### 中期优化（1-3 个月）
1. **购物篮交叉销售与高峰时段排班**：利用特征工程识别出的购物篮行数（`invoice_line_count`）、客户历史频次与时段季节性特征，结合 **Random Forest Regressor**（测试集 R2 = **0.3657**）部署订单价值动态预测与个性化组合推荐。
2. **跨境市场差异化定价与履约**：依据假设检验中市场分组的显著差异（FDR q < 0.05），针对高客单价国际市场优化物流履约与阶梯包邮门槛。

### 长期数据治理（3-6 个月）
1. **匿名访客身份打通（Guest-to-Member）**：当前存在大量匿名交易记录，建议通过登录激励与会员积分体系提升客户 ID 绑定率，进一步释放全生命周期价值（CLV）建模精度。

## 7. 方法论透明性与局限性声明
1. **防泄漏与可复现保障**：所有数据缩放、缺失填补与类别编码均严格封装在 `scikit-learn Pipeline + ColumnTransformer` 内并在训练集单独拟合；对可由公式直接重构目标变量的共线原始列（如 `leakage_excluded = ['Quantity', 'UnitPrice']`）已自动剔除，确保测试集评估无数据泄漏。
2. **数值防幻觉机制**：本报告内全部统计指标、p 值、FDR q 值、回归系数及模型成绩均由 Python（Pandas / SciPy / Statsmodels / Scikit-learn）确定性计算并写入 `evidence_ledger.json`，由 LangGraph 的 Critic 节点执行逐项数值校验与完整性审校。
3. **方法局限性与适用边界**：观测数据上的 OLS / Logit 与机器学习模型反映统计相关性与预测力，并不直接等同于因果推断；大规模样本下 p 值易趋近于 0，因此本报告强制联合汇报效应量（Cohen's d / η² / Cramér's V / Odds Ratio）作为业务显著性判据。

