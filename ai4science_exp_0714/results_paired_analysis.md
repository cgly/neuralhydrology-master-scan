# AI4Science Donau 实验：站点集对齐后的配对统计

> 数据: FdmExp/per_station_metrics.csv | 共同有效站(6 模型 NSE+KGE 均非 NaN): **574**
> 各模型原始有效站数: CudaLSTM-A=608, CudaLSTM-B=608, TreeScan-empty=574, TreeScan-shuffled=574, TreeScan-real=574, TreeScan-real-uponly=574
> 分层依据: treescan_step1/station_tau_stats.csv（可分辨接收站 42 个在共同集内）

### NSE（共同站点集 n=574）

| 模型 | median | mean | P25 | P75 |
|---|---:|---:|---:|---:|
| CudaLSTM-A | 0.646 | 0.543 | 0.538 | 0.741 |
| CudaLSTM-B | 0.652 | 0.563 | 0.563 | 0.740 |
| TreeScan-empty | 0.592 | 0.529 | 0.471 | 0.670 |
| TreeScan-shuffled | 0.603 | 0.540 | 0.491 | 0.686 |
| TreeScan-real | 0.651 | 0.586 | 0.544 | 0.724 |
| TreeScan-real-uponly | 0.634 | 0.572 | 0.531 | 0.716 |

### NSE：配对 delta（逐站，Wilcoxon 符号秩）

| 对比 | median Δ | 胜率 | p |
|---|---:|---:|---:|
| TreeScan-real − TreeScan-shuffled | +0.034 | 77% | 3.2e-47 |
| TreeScan-real − TreeScan-empty | +0.044 | 84% | 5.9e-67 |
| TreeScan-shuffled − TreeScan-empty | +0.013 | 69% | 4.5e-22 |
| TreeScan-real − TreeScan-real-uponly | +0.013 | 65% | 1.3e-18 |
| TreeScan-real − CudaLSTM-A | +0.000 | 50% | 8.5e-01 |
| TreeScan-real − CudaLSTM-B | -0.010 | 44% | 1.5e-02 |
| CudaLSTM-B − CudaLSTM-A | +0.010 | 56% | 4.5e-04 |
| TreeScan-empty − CudaLSTM-B | -0.056 | 22% | 3.3e-42 |

### NSE·拓扑净效应：TreeScan-real − TreeScan-empty 分层

| 分层 | n | median Δ | 胜率 |
|---|---:|---:|---:|
| 可分辨接收站(τ路径≥1d,c=2) | 42 | +0.159 | 90% |
| 嵌套站(有上游) | 279 | +0.065 | 89% |
| headwater(无上游) | 295 | +0.032 | 80% |

### NSE·vs 物理聚合基线：TreeScan-real − CudaLSTM-A 分层

| 分层 | n | median Δ | 胜率 |
|---|---:|---:|---:|
| 可分辨接收站(τ路径≥1d,c=2) | 42 | -0.111 | 7% |
| 嵌套站(有上游) | 279 | -0.015 | 44% |
| headwater(无上游) | 295 | +0.012 | 56% |

### KGE（共同站点集 n=574）

| 模型 | median | mean | P25 | P75 |
|---|---:|---:|---:|---:|
| CudaLSTM-A | 0.733 | 0.686 | 0.608 | 0.806 |
| CudaLSTM-B | 0.735 | 0.703 | 0.648 | 0.809 |
| TreeScan-empty | 0.630 | 0.614 | 0.533 | 0.720 |
| TreeScan-shuffled | 0.629 | 0.608 | 0.524 | 0.720 |
| TreeScan-real | 0.692 | 0.665 | 0.590 | 0.764 |
| TreeScan-real-uponly | 0.643 | 0.625 | 0.541 | 0.728 |

### KGE：配对 delta（逐站，Wilcoxon 符号秩）

| 对比 | median Δ | 胜率 | p |
|---|---:|---:|---:|
| TreeScan-real − TreeScan-shuffled | +0.046 | 76% | 7.1e-47 |
| TreeScan-real − TreeScan-empty | +0.042 | 75% | 2.0e-40 |
| TreeScan-shuffled − TreeScan-empty | -0.001 | 48% | 1.8e-02 |
| TreeScan-real − TreeScan-real-uponly | +0.040 | 84% | 1.4e-65 |
| TreeScan-real − CudaLSTM-A | -0.040 | 36% | 4.2e-12 |
| TreeScan-real − CudaLSTM-B | -0.054 | 30% | 2.4e-27 |
| CudaLSTM-B − CudaLSTM-A | +0.011 | 56% | 4.1e-06 |
| TreeScan-empty − CudaLSTM-B | -0.097 | 16% | 4.3e-62 |

### KGE·拓扑净效应：TreeScan-real − TreeScan-empty 分层

| 分层 | n | median Δ | 胜率 |
|---|---:|---:|---:|
| 可分辨接收站(τ路径≥1d,c=2) | 42 | +0.189 | 98% |
| 嵌套站(有上游) | 279 | +0.075 | 89% |
| headwater(无上游) | 295 | +0.015 | 61% |

### KGE·vs 物理聚合基线：TreeScan-real − CudaLSTM-A 分层

| 分层 | n | median Δ | 胜率 |
|---|---:|---:|---:|
| 可分辨接收站(τ路径≥1d,c=2) | 42 | -0.054 | 19% |
| 嵌套站(有上游) | 279 | -0.045 | 34% |
| headwater(无上游) | 295 | -0.036 | 37% |
