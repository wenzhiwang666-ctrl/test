# 算法自动选型设计智能体方案

## 1. 目标定义

构建一个“算法自动选型设计智能体（Auto Algo Designer Agent）”，输入为：

- 原始数据（训练集/验证集/可选测试集）
- 输入输出字段定义（X/Y）
- 业务目标与约束（例如：精度、时延、可解释性、资源上限）

输出为：

1. 自动任务识别（分类/回归/时序预测/排序/检索/生成等）
2. 自动算法流程设计（数据处理、特征工程、模型候选、训练策略）
3. 自动构建 dataloader
4. 自动生成可执行训练与验证 pipeline
5. 自动反思与迭代优化（失败分析 -> 改进设计 -> 再训练）
6. 在达到目标或达到最大迭代次数后，输出最优方案与审计报告

---

## 2. 顶层架构

建议采用“多角色智能体 + 工作流编排 + 实验追踪”的结构：

- **Orchestrator（总控）**：控制迭代轮次、状态机、停止条件
- **Task Analyst（任务分析器）**：识别任务类型、目标函数、评估指标
- **Data Profiler（数据剖析器）**：分析缺失值、分布、类别不平衡、泄漏风险
- **Pipeline Designer（流程设计器）**：生成算法候选与处理策略
- **DataLoader Builder（数据加载器构建器）**：根据 schema 自动生成加载逻辑
- **Trainer/Evaluator（训练验证器）**：执行训练、验证、记录指标
- **Reflector（反思器）**：失败归因（欠拟合/过拟合/数据问题/目标错配）
- **Optimizer（优化器）**：提出下一轮变更（模型、超参、损失、采样、增强）
- **Report Generator（报告器）**：输出决策链路、最佳模型与上线建议

建议工具层：

- 元数据与 schema 注册（JSON Schema / Pydantic）
- 实验管理（MLflow / Weights & Biases）
- 特征处理（sklearn/pandas/polars）
- 模型库（XGBoost/LightGBM/CatBoost/PyTorch）
- 超参搜索（Optuna）
- 工作流（Prefect/Airflow 或 lightweight 状态机）

---

## 3. 核心状态机

```text
INIT
  -> INGEST_DATA
  -> INFER_TASK
  -> PROFILE_DATA
  -> DESIGN_PIPELINE
  -> BUILD_DATALOADER
  -> TRAIN
  -> VALIDATE
  -> CHECK_GOAL
      -> SUCCESS (if met)
      -> REFLECT
          -> OPTIMIZE
          -> TRAIN (next iteration)
      -> STOP_MAX_ITER (if iteration >= N)
```

### 停止条件

- 达成目标：主指标 >= 阈值，且关键约束满足（例如延迟 < 50ms）
- 达到最大迭代次数：`iter >= max_iter`
- 提前终止：连续 k 轮无改进（early stop on search）

---

## 4. 输入规范与任务识别

### 4.1 输入契约（建议）

```yaml
project:
  name: xxx
  objective_text: "提高二分类AUC并控制推理时延"
constraints:
  primary_metric: auc
  target: 0.92
  latency_ms_max: 30
  model_size_mb_max: 200
  max_iter: 15
  budget_gpu_hours: 20

data:
  train_path: data/train.parquet
  valid_path: data/valid.parquet
  test_path: data/test.parquet
  schema:
    features:
      - name: age
        dtype: numerical
      - name: city
        dtype: categorical
      - name: history_seq
        dtype: sequence
    label:
      name: y
      dtype: binary
```

### 4.2 任务自动识别规则（示例）

- `label.dtype == binary` -> 二分类
- `label.dtype == multiclass` -> 多分类
- `label.dtype == numerical` -> 回归
- 存在时间索引 + future target -> 时序预测
- query-doc 结构 -> 排序/检索
- 文本输入 + 文本输出 -> 生成任务

若规则冲突，触发 LLM 判别并要求解释（可审计）。

---

## 5. 自动算法选型策略（分层）

采用“先宽后窄”的候选生成：

1. **Baseline 层（快）**：
   - 表格：LogReg / RandomForest / LightGBM
   - 文本：TF-IDF + Linear
   - 图像：预训练 backbone + linear probe
2. **Strong Baseline 层（中）**：
   - 表格：CatBoost/XGBoost tuned
   - 文本：BERT 微调
   - 时序：TFT / N-BEATS / LSTM baseline
3. **Advanced 层（重）**：
   - 多模态融合、蒸馏、集成、任务特定架构

### 候选排序分数

`score = w1*expected_metric - w2*train_cost - w3*inference_cost + w4*robustness`

依据数据规模、特征类型、算力预算、时延约束动态打分。

---

## 6. 自动 DataLoader 设计

### 6.1 生成流程

1. 读取 schema + 样本探查（前 N 行）
2. 推断字段处理器：
   - numerical -> 缺失填补、标准化/分箱
   - categorical -> 编码（target/one-hot/embedding）
   - text -> tokenizer
   - sequence -> padding/mask
3. 生成 dataset 类 + collate_fn
4. 自动注入 train/valid/test split 与 sampler（如 class-balanced）

### 6.2 关键能力

- 自动检查 label 泄漏字段（和 label 高相关但仅后验可用）
- 自动处理长尾类别与样本不平衡（重采样/损失加权）
- 自动缓存与并行加载（num_workers/prefetch/pin_memory）

---

## 7. 训练与验证流水线

### 7.1 训练模板

- 固定随机种子、日志目录、可复现配置快照
- 优化器、学习率策略、混合精度、梯度裁剪
- checkpoint 保存策略：best + last

### 7.2 验证模板

- 主指标 + 次指标 + 约束指标（速度、内存、模型大小）
- k-fold（小数据）或 holdout（大数据）
- 校准评估（ECE/Brier）与鲁棒性评估（分桶/分群）

---

## 8. 反思与迭代优化机制（关键）

每轮验证后执行“结构化反思卡”：

```json
{
  "iteration": 4,
  "result": {"auc": 0.901, "target": 0.92},
  "gap": 0.019,
  "diagnosis": ["轻度过拟合", "类别不平衡", "高基数类别编码不足"],
  "evidence": ["train_auc 0.97 vs valid_auc 0.90", "minority recall 低"],
  "next_actions": [
    "切换 focal loss + class weight",
    "对高基数类别改为 target encoding + smoothing",
    "增加早停与更强正则"
  ],
  "risk": ["target encoding 泄漏风险需CV编码"]
}
```

### 优化动作库（Action Library）

- 数据层：去泄漏、异常值裁剪、重采样、数据增强
- 特征层：交叉特征、编码策略切换、特征选择
- 模型层：模型家族切换、集成、蒸馏
- 训练层：损失函数替换、LR/WD 调整、batch 策略
- 推理层：量化、剪枝、导出优化

通过规则 + LLM 选择前 1~3 个高收益动作进入下一轮，避免搜索爆炸。

---

## 9. 评估与守护机制

- **离线达标**：主指标达标 + 约束达标
- **稳定性**：不同随机种子方差可控
- **泛化性**：时间切分验证/跨域验证
- **安全护栏**：
  - 禁止使用未来信息字段
  - 数据漂移检测（PSI/KS）
  - 训练失败自动降级到最近可用模型

---

## 10. 最小可用版本（MVP）落地建议

### Phase 1（2~4 周）

- 支持表格二分类/回归
- 算法候选：LogReg + LightGBM + XGBoost
- 自动 dataloader（tabular）
- 单目标优化 + 反思迭代（max_iter <= 10）

### Phase 2（4~8 周）

- 增加文本/时序任务
- 引入 Optuna 搜索
- 多目标约束（精度 + 时延 + 模型大小）

### Phase 3（8~12 周）

- 多模态与集成学习
- 上线前自动验收报告 + shadow 测试建议

---

## 11. 你可以直接给智能体的系统提示词（草案）

> 你是算法自动选型设计智能体。你的目标是：根据输入数据、输出定义和业务目标，自动设计并执行算法流程，直到达成目标或达到最大迭代次数。
> 
> 每轮必须执行：
> 1. 数据与任务分析；
> 2. 生成候选 pipeline；
> 3. 自动构建 dataloader；
> 4. 训练与验证；
> 5. 输出结构化反思（失败原因、证据、改进动作）；
> 6. 决定是否进入下一轮。
> 
> 硬性要求：
> - 不得使用任何疑似标签泄漏字段；
> - 记录所有实验配置与结果，确保可复现；
> - 优先满足用户指定主指标与约束；
> - 在不确定时给出保守方案并说明风险。

---

## 12. 建议的工程目录

```text
auto_algo_agent/
  configs/
    task_defaults.yaml
  core/
    orchestrator.py
    state_machine.py
    objective.py
  agents/
    task_analyst.py
    data_profiler.py
    pipeline_designer.py
    dataloader_builder.py
    trainer_evaluator.py
    reflector.py
    optimizer.py
    reporter.py
  pipelines/
    tabular.py
    text.py
    timeseries.py
  actions/
    action_library.py
  prompts/
    system_prompt.md
  logs/
  reports/
```

---

## 13. 成功标准（Definition of Done）

- 在至少 3 个不同数据集上，自动流程可稳定运行到结束
- 相比人工 baseline，主指标有统计显著提升或成本显著下降
- 每次运行都能产出完整审计报告（设计理由 + 迭代轨迹 + 最终推荐）

