# TreeScanLSTM：河网树上的 Selective-SSM 汇流模型

> 中文技术文档 —— 代码注释 + 建模思想 + 功能说明
>
> 相关文件：
> - 模型：`neuralhydrology/modelzoo/treescanlstm.py`
> - 数据集：`neuralhydrology/datasetzoo/lamahstacked.py`
> - 配置扩展：`neuralhydrology/utils/config.py`（4 个新增 property）
> - Loss 修复：`neuralhydrology/training/loss.py`（空 mask / NaN std 防护）
> - 测试：`test/test_treescanlstm.py`（8 个测试）

---

## 1. 一句话概述

**TreeScanLSTM = Kratzert 式 lumped LSTM（原样保留）+ 河网树上的有向 selective-SSM 扫描（新增）**。每个 gauge 站先用共享 LSTM 独立编码自己的局地气象强迫，然后 hidden state 沿真实河网树做一次"上游→下游"的衰减递推（可选反向），其中 SSM 离散化步长 Δ 由河段属性（长度/落差/坡度）与来流状态共同参数化——**Δ 获得了物理身份：传播时间**。

## 2. 建模思想

### 2.1 要解决的问题

经典范式（CudaLSTM + 总上游面积聚合强迫，即 LamaH-A 用法）有三个结构性瓶颈：

1. **强迫聚合毁掉空间异质性**：把 13 万 km² 流域的降水做面积加权平均，"雨下在出口附近还是源头"在输入端就被抹掉，而这决定洪峰的时间与形状；
2. **嵌套 gauge 的物理约束被浪费**：859 个站被当作 859 个独立任务，但嵌套站满足硬约束"下游 ≈ 上游演算 + 区间产流"；
3. **N 个站要 N 次前向**。

TreeScanLSTM 的回应：保留每个区间流域（LamaH-B）的局地强迫，"哪里下的雨、走多远、衰减多少"由**显式的树结构算子**表达；每个内部 gauge 成为汇流路径上的有监督检查点；一次前向输出全部站点。

### 2.2 核心数学：树上的对角 selective SSM

对每个时间切片，状态沿河网树递推（`children(v)` = v 的直接上游站）：

```
r_v = h_v + Σ_{c ∈ children(v)}  Ā_e ⊙ r_c                    （汇流递推）

Ā_e = exp(−Δ_e · exp(A_log))                                  （对角 SSM 离散化）

Δ_e = softplus( W_attr·[dist_hdn, elev_diff, strm_slope]_e    （传播时间先验）
              + W_state·r_c )                                 （流量依赖波速 = selectivity）
```

展开后，上游站 u 对下游站 v 的贡献是**沿 flow path 的衰减连乘**：

```
r_v ∋ ( Π_{e ∈ path(u→v)} Ā_e ) ⊙ h_u
```

这是 Mamba 转移矩阵累乘 `Ā×_{j:i}` 的树推广。三个成分的物理身份：

| 成分 | 数学角色 | 水文语义 |
|---|---|---|
| `A_log`（H 维可学习向量） | 每个隐通道的固有衰减速率 | 该类信息沿河传播的衰减快慢 |
| `W_attr · 边属性` | Δ 的静态先验 | 河段越长/越缓 → 传播时间越长 → 衰减越强 |
| `W_state · r_c` | Δ 的输入依赖（selectivity） | 洪水波速随流量变化（运动波理论一阶事实） |

**与文献的谱系关系**：
- vs **Mamba/Mamba2**：selective scan 的信息内容 ≡ semiseparable 结构化 mask（SSD 对偶）；树上的路径连乘对应 **HSS（hierarchically semiseparable）矩阵**——1D scan 的树推广，代数出身干净。
- vs **GrootVL**（MST 树扫描）：GrootVL 在线学习 MST，牺牲并行性且未报 latency；河网树是**物理给定的静态树**，可离线预编译层级、按层并行——动态拓扑税一分不交。
- vs **RiverMamba / VMamba**（空间填充曲线）：通用扫描曲线不携带物理量（RiverMamba 自己的消融显示曲线选择几乎不影响结果）；这里扫描顺序**和**步长都携带物理量。
- vs **GNN 消息传递**：GNN 是无方向的迭代平滑（易过平滑、方向信息丢失）；这里是有方向、带累乘衰减、单遍精确的结构化线性算子。

### 2.3 保守扩展设计（归因得以成立的前提）

- 融合尺度 `γ_up / γ_down` **零初始化** → t=0 时模型严格退化为共享参数的 lumped LSTM，拓扑通道只有梯度发现其有用时才被打开；
- 空边文件下 fusion 退化为 self-residual → real / shuffled(打乱树) / empty(无边) 三个变体**参数量严格相同**，构成干净的归因阶梯；
- 上/下游方向**参数分离**：上游→下游是物理汇流（因果的，有单元测试保证）；下游→上游是非物理的"隐式同化"，独立开关（`tree_scan_downstream`）。

### 2.4 已验证的实验信号（128 站 LamaH-CE-B 子网，test 2003–2017，单 seed）

| 变体 | NSE median | KGE median |
|---|---|---|
| real（真实河网） | **0.721** | **0.761** |
| shuffled（同树形、站点乱置换） | 0.685 | 0.687 |
| empty（无边） | 0.701 | 0.682 |

配对检验：real−empty KGE median +0.055（胜率 81%，Wilcoxon p=1.2e-14）；**shuffled−empty 无差异**（p≈0.2–0.5）→ 增益来自真实拓扑而非任意跨站混合或容量。嵌套站增益 > headwater（KGE +0.086 vs +0.046）——增益梯度沿汇流结构分布，符合机制预测。

---

## 3. 代码逐段中文注释

### 3.1 `read_river_edges` —— 边文件解析

边文件同时定义**站点集合、站点顺序（行序）、树结构、边属性**，是 dataset 与 model 之间的共享契约。LamaH 的 `Stream_dist.csv`（`ID;NEXTDOWNID;dist_hdn;elev_diff;strm_slope`）无需加工即为合法输入。

```python
def read_river_edges(edges_file):
    table = pd.read_csv(edges_file, sep=None, engine="python")   # 自动嗅探 , 或 ; 分隔符
    gauge_col = _find_column(table.columns, _GAUGE_COLUMNS)      # 找 ID 列
    down_col = _find_column(table.columns, _DOWNSTREAM_COLUMNS)  # 找 NEXTDOWNID 列

    stations = [str(int(v)) for v in table[gauge_col]]           # 行序 = 全局站点顺序
    station_to_index = {s: i for i, s in enumerate(stations)}

    # 除 ID/NEXTDOWNID 外的所有数值列自动成为边属性（河段长度、落差、坡度……）
    attr_cols = [c for c in table.columns
                 if c not in (gauge_col, down_col) and pd.api.types.is_numeric_dtype(table[c])]

    sources, targets, attributes = [], [], []
    for row_index, value in enumerate(table[down_col]):
        if pd.isna(value) or int(value) <= 0:      # NEXTDOWNID ≤ 0 = 出口，无下游边
            continue
        downstream = str(int(value))
        if downstream not in station_to_index:     # 下游站不在本子网内 → 剪掉该边
            continue
        sources.append(row_index)                  # 边方向：上游(source) → 下游(target)
        targets.append(station_to_index[downstream])
        attributes.append([...])                   # 该边的属性行

    # 边属性跨边 z-score，作为 Δ 网络的输入
    edge_attributes = (edge_attributes - mean) / std
    return stations, edge_index, edge_attributes
```

### 3.2 `_edge_levels` —— 扫描层级预编译（并行化的关键）

树是静态的，初始化时给每条边分配一个"处理层级"，forward 中只需按层循环（循环次数 = 树深，本 128 站子网约 11 层），**每层内所有边、所有 batch×time 切片一次向量化处理**。

```python
def _edge_levels(edge_index, n_nodes, upstream):
    # 上游扫描（信息 source→target 流动）：
    #   边的层级 = 其 target 节点在树上的"高度"（叶子高度 0）。
    #   保证处理某条边时，其 source 的全部来水（更低层级的边）已经聚合完毕。
    if upstream:
        height[v] = 1 + max(height(children(v)), default=-1)   # 迭代 DFS 计算，防递归爆栈
        return [height[target(e)] for e in edges]

    # 下游扫描（root→leaf，边反向使用）：
    #   边的层级 = 接收方（原 source，即子节点）的"深度"（root 深度 0）。
    #   保证父节点先收到它自己的上游上下文，再传给子节点。
    depth[v] = 0 if v 是 root else depth[parent(v)] + 1
    return [depth[source(e)] for e in edges]
```

### 3.3 `_TreeScan` —— 一次有向扫描（Idea 2 的核心模块）

```python
class _TreeScan(nn.Module):
    def __init__(self, hidden_size, n_edge_attributes):
        self.state_to_delta = nn.Linear(hidden_size, hidden_size)  # Δ 的状态依赖项（selectivity）
        self.attr_to_delta = nn.Linear(n_edge_attributes, hidden_size)  # Δ 的河段属性先验
        self.a_log = nn.Parameter(torch.zeros(hidden_size))        # log 尺度的固有衰减速率

    def forward(self, states, edge_source, edge_target, edge_level, edge_attributes):
        # states: [M, N, H]，M = batch×time（时间维被摊平成大 batch，空间递推对每个时间切片独立）
        routed = states                                  # 递推初值：r_v = h_v（自身产流状态）
        for level in range(min_level, max_level + 1):    # 只循环树深
            selected = edge_level == level               # 本层所有边
            incoming = routed[:, sources]                # 来流状态 r_c（已在更低层完成聚合）

            # Δ_e = softplus(状态项 + 属性项)：传播时间，恒正
            delta = F.softplus(self.state_to_delta(incoming)
                               + self.attr_to_delta(edge_attributes[selected]))

            # Ā_e = exp(−Δ·exp(A_log)) ∈ (0,1)：对角 SSM 的标准离散化（Mamba 同款）
            decay = torch.exp(-delta * torch.exp(self.a_log))

            # r_target += Ā ⊙ r_source：汇流点自然多对一累加（index_add 非原地，autograd 安全）
            routed = routed.index_add(1, targets, decay * incoming)
        return routed
```

设计要点：
- **Δ 用 `incoming = routed`（而非原始 h）**：来流状态已包含更上游的累积信息，波速依赖"当前来了多少水"，物理上更对；
- **多跳衰减自动连乘**：k 级上游的贡献经过 k 次 decay 相乘——路径积分式衰减不需要显式实现，递推自带；
- **树的无环性保证单遍精确**：不像 GNN 需要多轮消息传递逼近。

### 3.4 `TreeScanLSTM.__init__` —— 组装

```python
class TreeScanLSTM(BaseModel):
    module_parts = ['encoder', 'upstream_scan', 'downstream_scan',
                    'upstream_out', 'downstream_out', 'head']   # NH finetune 约定

    def __init__(self, cfg):
        super().__init__(cfg=cfg)   # BaseModel 设定 output_size = len(target_variables) = N站×每站目标数

        # ① 读边文件：站点顺序 / 边 / 边属性；层级预编译后全部注册为 buffer（随模型迁移设备）
        stations, edge_index, edge_attributes = read_river_edges(cfg.river_edges_file)
        self.register_buffer("edge_level_up",  _edge_levels(..., upstream=True))
        self.register_buffer("edge_level_down", _edge_levels(..., upstream=False))

        # ② 解析堆叠特征名（"prec#71" 按 #station 后缀分组），校验每站特征数一致
        self._dynamic_keys = self._grouped_feature_names(cfg.dynamic_inputs, ...)

        # ③ 静态属性：从 tree_static_attributes_file（如 Catchment_attributes.csv）直接加载，
        #    跨站点 z-score 后注册为 buffer。
        #    ——为什么不走 NH 的 static_attributes 管线：单一虚拟流域没有"跨流域方差"，
        #      NH 的 basin-attribute 归一化必然产生 std=0/NaN（实测撞上，故显式绕开）。
        static_features = self._load_static_features(cfg)

        # ④ 共享的每站时序编码器（= CudaLSTM 的角色）
        self.encoder = nn.LSTM(input_size=n_dynamic + n_static, hidden_size=cfg.hidden_size, ...)

        # ⑤ 两个方向的树扫描，参数独立（上游=物理汇流，下游=隐式同化）
        self.upstream_scan  = _TreeScan(cfg.hidden_size, n_edge_attributes)
        self.downstream_scan = _TreeScan(cfg.hidden_size, n_edge_attributes)

        # ⑥ 融合尺度零初始化：t=0 时严格等于 lumped LSTM（保守扩展 + 公平归因的前提）
        self.upstream_scale  = nn.Parameter(torch.zeros(1))
        self.downstream_scale = nn.Parameter(torch.zeros(1))

        # ⑦ 每站共享预测头（NH get_head，regression）
        self.head = get_head(cfg, n_in=cfg.hidden_size, n_out=每站目标数)
```

### 3.5 `forward` —— 张量流水线

```python
def forward(self, data):
    # ① 按站点分组重组动态输入：dict{name: [B,T,1]} → [B, T, N, F]
    x_d = torch.cat([torch.cat([data['x_d'][name] for name in group], -1).unsqueeze(2)
                     for group in self._dynamic_keys], dim=2)

    # ② 静态属性广播拼接：[N,S] → [B,T,N,S]，与气象逐时刻拼接
    x_d = torch.cat([x_d, self.static_features.expand(...)], dim=-1)

    # ③ 共享 LSTM 每站独立编码：[B,T,N,F+S] → [B·N, T, ·] → LSTM → h [B, N, T, H]
    #    到这里为止 = 参数共享的 lumped LSTM（Kratzert 范式原样保留）
    encoder_output, _ = self.encoder(encoder_input)

    # ④ 时间维摊平成大 batch，做树扫描：[B·T, N, H]
    flat = hidden.permute(0, 2, 1, 3).reshape(B*T, N, H)
    routed_up = self.upstream_scan(flat, edge_source, edge_target, edge_level_up, edge_attrs)
    fused = flat + self.upstream_scale * self.upstream_out(routed_up)     # γ 零初始化
    if self.cfg.tree_scan_downstream:                                     # 可选反向扫描
        routed_down = self.downstream_scan(flat, edge_target, edge_source, edge_level_down, ...)
        fused = fused + self.downstream_scale * self.downstream_out(routed_down)

    # ⑤ 每站预测头 → 站点主序展平，匹配堆叠 target 顺序
    y_hat = self.head(self.dropout(fused))['y_hat'].reshape(B, T, self.output_size)
    return {'y_hat': y_hat}
```

### 3.6 配套组件（简述）

**`LamaHStacked`（datasetzoo）**——"虚拟流域"技巧：NH 的样本天然是单流域时间窗，空间模型拿不到跨站信息。此类把 N 个站叠成**一个**虚拟流域：动态特征/目标命名为 `prec#71`、`qobs#399`（站点主序），复用 NH 官方 LamaH loader（含 qobs 按 `area_gov` 归一为 mm/d）。配置里只写基础名（`prec`、`qobs`），初始化时自动展开（幂等，评估时重载已展开的配置不会二次展开）。basin 文件只写一行任意 id（站点集由边文件定义）。

**Loss 防护（`loss.py`）**——NH 逐 target 计算 loss；全缺测 target（如无观测站）mask 后为空张量，`mean(空)=NaN` 会毒化总 loss。单 target 经典用法碰不到，多站 target 必踩。已给 `MaskedMSELoss` / `MaskedNSELoss` 加空 mask 与 NaN std 防护（缺测站被跳过而非毒化训练）。

**Loss 语义等价性（重要，写论文用）**——stacked 数据集的 target 是**逐站 z-score** 的，因此 stacked + 普通 MSE 数学上 ≈ per-station NSE 等权（每站误差 ÷ 自己训练期 std²，正是 Kratzert NSE loss 的归一化，仅差 eps 项）。与 CudaLSTM-A 的"全局归一 + NSE loss"配方语义对齐。注意：**stacked 下不要再开 NSE loss**（会双重加权）。

**新增配置键（`config.py`）**：

| 键 | 作用 |
|---|---|
| `river_edges_file` | 边文件路径（行序=站点顺序；额外数值列=边属性） |
| `tree_scan_downstream` | 是否启用下游→上游反向扫描（默认 True） |
| `tree_static_attributes_file` | 静态属性 CSV（如 `Catchment_attributes.csv`） |
| `tree_static_attributes` | 使用的属性列名列表 |

### 3.7 张量形状速查

| 阶段 | 形状 |
|---|---|
| 堆叠动态输入 | `[B, T, N, F]`（B=时间窗数，T=seq_length，N=站数，F=每站气象特征数） |
| 静态属性 buffer | `[N, S]` → 广播 `[B, T, N, S]` |
| LSTM 输入/输出 | `[B·N, T, F+S]` → `[B, N, T, H]` |
| 树扫描 | `[B·T, N, H]`（层级循环次数 = 树深） |
| 输出 | `y_hat [B, T, N·每站目标数]`（站点主序） |

---

## 4. 使用说明

### 4.1 最小配置示例

```yaml
dataset: lamah_b_stacked          # lamah_a/b/c_stacked 三选一
data_dir: /path/to/LamaH-CE-daily/raw
river_edges_file: /path/to/edges.csv        # 可直接用 Stream_dist.csv 或其子集
model: treescanlstm
head: regression                  # 目前仅支持 regression
tree_scan_downstream: True
tree_static_attributes_file: /path/to/Catchment_attributes.csv
tree_static_attributes: [area_calc, elev_mean, slope_mean]

dynamic_inputs: [prec, 2m_temp_mean, ...]   # 基础名即可，自动展开为 prec#站号
target_variables: [qobs]
loss: MSE                         # 逐站归一化下 ≈ per-station NSE；勿用 NSE（双重加权）
# train/validation/test basin 文件均只写一行任意 id（如 stacked）
```

### 4.2 拓扑消融

换 `river_edges_file` 即可：真实树 / 打乱树（同树形、站点置换）/ 空边（`NEXTDOWNID=0`），三者参数量严格相同。生成脚本见 `topoIDEAs/experiments/treescan_step1/`。

### 4.3 测试清单（`test/test_treescanlstm.py`，8 项）

边文件解析｜常数 Δ 下链式路由精确代数（`r_root = h_c + Ā·h_b + Ā²·h_a`）｜零初始化等价（有边=无边）｜**树上因果性**（关闭下游扫描后，扰动下游站不影响上游预测；扰动 headwater 影响全部下游）｜静态属性文件加载与行序对齐｜梯度流｜堆叠命名辅助函数。

## 5. 已知边界

1. **同时刻传播**：日尺度下河段传播时间 <1 天，同时间切片扫描成立；小时尺度需升级为跨时刻的 space-time 传播（Δ 直接变成真实时间偏移）。
2. **单虚拟流域的语义代价**：`batch_size` = 时间窗数；NSE 类 loss 需走"逐站归一 + MSE"的等价路线；per-basin 评估由 per-target 指标承接。
3. **仅支持 regression head**；probabilistic heads（GMM/CMAL）未适配。
4. 全网 859 站的显存与树深（Donau 主干）尚未压测，正式实验前需在服务器上确认。
5. 假设河网无环（真实水文数据满足；人工边文件含环会导致层级计算死循环）。
