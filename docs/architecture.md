# DataPulse-Agent 系统架构与 Prompt 迭代设计说明

## 1. LangGraph 多阶段状态机架构

```mermaid
flowchart TD
    START([用户输入 CSV / Parquet / Excel]) --> N1[1. profile_data<br/>大规模数据画像 & 任务/目标推断]
    N1 -->|v1_baseline| N7
    N1 -->|v2 / v3| N2[2. plan_and_clean<br/>DeepSeek 清洗策略规划 & 五维质量审计]
    N2 --> N3[3. engineer_features<br/>时序/对数/频次/RFM 特征工程 & MI 排序]
    N3 --> N4[4. statistical_analysis<br/>SciPy 参数/非参数检验 + BH-FDR + Statsmodels OLS/Logit]
    N4 --> N5[5. ml_modeling<br/>无泄漏 Sklearn Pipeline 多模型基准 & 置换重要性]
    N5 --> N6[6. generate_visualizations<br/>6 张 200-DPI 中文出版级图表]
    N6 --> N7[7. write_report<br/>Evidence Ledger 组装 + DeepSeek/核验报告生成]
    N7 -->|v1 / v2| N9
    N7 -->|v3_full_agent| N8{8. critic_verify<br/>数值防幻觉 & 统计严谨性审校}
    N8 -->|不通过且 rev < max_revisions| N7
    N8 -->|通过或达上限| N9[9. export_artifacts<br/>导出 report.md / report.pdf / evidence_ledger.json]
    N9 --> END_NODE([输出交付物 & Streamlit 交互展示])
```

## 2. 三阶段迭代演进（Prompt 链与工具链设计）

| 迭代阶段 | 架构形态 | 工具集成 | Prompt 机制 | 防幻觉保障 |
| :--- | :--- | :--- | :--- | :--- |
| **v1 Baseline** | 单轮直出 | 仅基础 `describe()` 概览 | 单段自由发挥 Prompt | 无数值校验，易遗漏或泛化 |
| **v2 Tool-Augmented** | 线性工具流水线 | Pandas 清洗 + 特征工程 + SciPy/Statsmodels + Sklearn + 6 图表 | 结构化工具结果喂入 Prompt | 依赖工具 JSON，无事后审校 |
| **v3 Full Agent** | LangGraph 状态图 + 条件回边 | 完整工具栈 + DeepSeek JSON 清洗规划 + 出版级 PDF 导出 | 三段式（Planner → Grounded Writer ↔ Critic） | Evidence Ledger 逐数字核验 + 自动修订闭环 |
