# ProbabilityTheory

用 Python 可视化概率论概念的小练习。

- `src/BinomialDistribution/`：二项分布 B(n, p) 的概率质量函数
- `src/CentralLimitTheorem/`：中心极限定理演示，从均匀分布采样，观察样本均值趋向正态分布（`interactive_clt.py` 是可交互版本）

![CLT](src/CentralLimitTheorem/clt_demonstration.png)

## 运行

```bash
uv sync
uv run python src/CentralLimitTheorem/main.py
```
