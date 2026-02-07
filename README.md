# Auto Algo Designer Agent (MVP)

基于设计文档实现的最小可运行版本，支持：

- 自动读取 CSV 数据并构建 train/valid 数据加载流程
- 自动任务识别（分类/回归）
- 自动 pipeline 设计（模型候选与选择）
- 自动训练、验证与目标检查
- 失败后反思并生成下一轮优化动作
- 输出完整 JSON 审计报告

## Quick Start

```bash
python run_agent.py --train path/to/train.csv --label y --metric accuracy --target 0.8 --max-iter 5
```

报告默认输出到 `reports/latest_report.json`。

## 运行测试

```bash
python -m unittest tests/test_smoke.py
```
