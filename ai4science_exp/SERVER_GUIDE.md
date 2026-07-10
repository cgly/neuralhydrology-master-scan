# AI4Science 实验服务器运行指南（Donau 608 站，seed=0，6 个 run）

> 实验定义见 HydroNotes `topics/treescan-lamah-experiment-plan.md`（E1 原子阶梯 + E4 轻量版）。
> 本目录（`experiments/ai4science/`）是自包含的：边文件、站点列表、配置生成器、启动脚本、E4 脚本全在其中。
> 本机（MPS）压测结论：stacked batch=4 → 1.67s/step（859 站），batch=8 爆内存——全套必须上服务器。

## 0. 实验清单（6 个 run，全部 seed=0）

| # | config | 组 | 说明 |
|---|---|---|---|
| 1 | `config_treescan_empty_s0.yml` | c | 无边（容量对照） |
| 2 | `config_treescan_shuffled_s0.yml` | d | 打乱树（拓扑对照，判官） |
| 3 | `config_treescan_real_s0.yml` | e | **真实 Donau 树（主实验）** |
| 4 | `config_treescan_real_uponly_s0.yml` | e2 | 真实树、仅上游扫描（downstream 消融） |
| 5 | `config_cudalstm_a_s0.yml` | a | CudaLSTM + LamaH-A（物理聚合基线，NSE loss，hidden 256） |
| 6 | `config_cudalstm_b_s0.yml` | b | CudaLSTM + LamaH-B（区间强迫、无拓扑） |

站点集：Donau 主河网 **608 站**（root=站 399），607 条边；`basins_donau.txt` 供 5/6 使用，stacked 组用 `basins_stacked.txt`（单行虚拟 id）。

## 1. 需要传到服务器的东西

```bash
SERVER=user@server            # ← 改成实际地址
REMOTE=/path/on/server        # ← 改成实际工作目录

# ① 修改过的 NeuralHydrology（含 treescanlstm/lamahstacked/config/loss 补丁）
rsync -av --exclude='.git' --exclude='__pycache__' \
    /Users/rafael/Downloads/neuralhydrology-master-scan/  $SERVER:$REMOTE/neuralhydrology-master-scan/

# ② 本实验目录（边文件/站点列表/配置生成器/脚本）
rsync -av /Users/rafael/Documents/topoIDEAs/experiments/ai4science/ \
    --exclude='runs' $SERVER:$REMOTE/ai4science/
```

数据：服务器需有 LamaH-CE daily **官方 raw 布局**（此前 topoIDEAs 配置显示集群上已有 `/mnt/inaisfs/data/home/zhuh_criait/hydroData/LamaH-CE-daily`）。上服务器后先验证布局：

```bash
DATA=/mnt/inaisfs/.../LamaH-CE-daily/raw     # ← 确认实际路径；要求其下有：
ls $DATA  # A_basins_total_upstrm  B_basins_intermediate_all  D_gauges  (至少这三个)
ls $DATA/B_basins_intermediate_all/2_timeseries/daily | wc -l   # 应为 859
ls $DATA/A_basins_total_upstrm/2_timeseries/daily | wc -l       # 应为 859
```

⚠️ 若服务器数据根目录不含 `raw/` 这一层（即 A_basins... 直接在 LamaH-CE-daily 下），`--data-root` 直接指向该目录即可——加载器按子目录名识别，不挑上层名字。

## 2. 环境搭建（一次性，~10 分钟）

```bash
conda create -n treescan python=3.11 -y
conda activate treescan
pip install torch --index-url https://download.pytorch.org/whl/cu121   # 按集群 CUDA 版本选
pip install -e $REMOTE/neuralhydrology-master-scan    # 会自动装 numpy/pandas/xarray/ruamel.yaml 等
pip install scipy                                      # extract_delta.py 需要

# 三行验证
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
python -c "from neuralhydrology.modelzoo.treescanlstm import TreeScanLSTM; print('model OK')"
cd $REMOTE/neuralhydrology-master-scan && python -m pytest test/test_treescanlstm.py -q   # 应 8 passed
```

不需要 `mamba_ssm`/`causal-conv1d`（那是 NH 的 Mamba 模型依赖，本实验不用）。

## 3. 按服务器环境重新生成配置（关键一步）

配置里的路径是生成时写死的绝对路径，**必须在服务器上重新生成**（`gen_configs.py` 以自身所在目录为锚，自动落对）：

```bash
cd $REMOTE/ai4science
python gen_configs.py \
    --device cuda:0 \
    --data-root $DATA \
    --stacked-batch-size 32 \
    --seeds 0
# 产出 6 个 config_*.yml + config_list.txt；抽查一个：
grep -E "device|data_dir|river_edges_file|batch_size" config_treescan_real_s0.yml
```

参数说明：`--stacked-batch-size 32` 是 A100-80G 的建议值（608 站 × seq365 × hidden64，激活约 2GB/批 ×反向 3–4 倍，余量充足）；40G 卡用 16。若以后要跑全量 859 站或 3 seeds：`--edges-prefix edges --basins basins_full_859.txt --seeds 0,1,2`。

## 4. 启动

### 4.1 单卡顺序跑（最省心）

```bash
cd $REMOTE/ai4science
chmod +x run_all.sh
tmux new -s ai4s     # 或 screen；防 ssh 断连
PY=python nohup ./run_all.sh > run_all.log 2>&1 &
tail -f run_all.log
```

`run_all.sh` 会对 `config_list.txt` 里每个配置依次 train + test 评估；单个失败不中断整体（日志里搜 `FAILED`）。

### 4.2 多卡并行（6 卡一晚全收）

```bash
cd $REMOTE/ai4science
i=0
for cfg in $(cat config_list.txt); do
    name="${cfg#config_}"; name="${name%.yml}"
    CUDA_VISIBLE_DEVICES=$i nohup env PY=python ONLY="$cfg" ./run_all.sh \
        > "run_${name}.log" 2>&1 &
    i=$((i+1))
done
```

注：配置里 device 统一写 `cuda:0`，用 `CUDA_VISIBLE_DEVICES` 做卡间隔离——不要改配置里的 device 编号。

### 4.3 预计耗时（A100 粗估，以第一个 epoch 实测为准）

| run | steps/epoch | 预计 |
|---|---|---|
| treescan ×4（batch 32） | ~215 | ~1.5–3 min/epoch → **1–1.5 h/run** |
| cudalstm_a/b（608 站 ×6900 天，batch 256） | ~16,400 | ~5–10 min/epoch → **2.5–4 h/run** |
| **合计** | | 单卡串行 ~10–14 h；6 卡并行 ~4 h |

## 5. 监控与健康检查

```bash
tail -f run_all.log | grep -E "Epoch|loss"     # 训练进度
nvidia-smi                                      # 显存/利用率
# 每 5 个 epoch 会打验证指标（per-station NSE/KGE 的 median 行，很长，属正常）
```

健康判据：① 第 1 个 epoch 的 avg_loss 应为有限值且逐 epoch 下降（stacked 组参考：128 站 pilot 首 epoch ~0.3）；② 任何 `Loss was NaN` 都不该出现（空 mask/NaN std 防护已打，出现即报 bug）；③ treescan 组显存稳定不增长。

## 6. 结果收集与判读

每个 run 的产物在 `runs/ai4s_<name>_<时间戳>/`：

```text
test/model_epoch025/test_metrics.csv    # ← 核心：per-station（stacked 组为 qobs#站号 列；cudalstm 组为每站一行）
config.yml / output.log / model_epoch025.pt
```

拉回本地分析（本地已有配对分析脚本模式，见 treescan_step1 的分析历史）：

```bash
rsync -av $SERVER:$REMOTE/ai4science/runs/ \
    /Users/rafael/Documents/topoIDEAs/experiments/ai4science/runs/ \
    --include='*/' --include='*.csv' --include='*.yml' --include='*.log' --exclude='*.pt'
# （权重不拉，省流量；E4 需要权重时单独拉 treescan_real 那一个 .pt）
```

**预注册判读**（写论文前先看这两条，防事后合理化）：
- P1：real > shuffled ≈ empty（per-station 配对 delta + Wilcoxon）；
- P-A：real vs cudalstm_a——整体持平即可接受，**关键看 48 个可分辨接收站**（`treescan_step1/station_tau_stats.csv` 里 `n_up_ge1d_c2>0`，Donau 内 42 个）上是否显著胜出。

## 7. E4 轻量版（treescan_real 跑完即可，几分钟）

```bash
cd $REMOTE/ai4science
python extract_delta.py --run-dir runs/ai4s_treescan_real_s0_<时间戳> \
    --max-days 200 --device cuda:0
# 输出: delta_physics_epoch25.csv + P-a（Δ–dist_hdn/slope Spearman）+ P-b（洪水期 Δ 变小？）
```

**必做对照**（防架构性伪影）：对一个**未训练**的 treescan_real 模型跑同样提取（train 0 epoch 或随机初始化后保存权重），P-a/P-b 信号应显著弱于训练后——smoke 预演（14 站）训练后已见 rho(slope)=−0.84、100% 边洪水期 Δ 更小，方向正确。

## 8. 故障排查

| 症状 | 原因/处理 |
|---|---|
| stacked 组 OOM | `--stacked-batch-size` 减半重新 gen_configs（40G 卡 → 16；24G → 8） |
| `... are not recognized config keys` | 用了原版 NH 而非修改版——确认 `pip install -e` 指向 neuralhydrology-master-scan |
| `contains no features for station X` | 边文件与数据不匹配/站点缺时序文件——核对 `--data-root` 与 §1 布局验证 |
| `Loss was NaN` | 不应出现（防护已打）；出现先查输入数据 NaN，再报 issue |
| cudalstm 组巨慢 | 正常（16k steps/epoch）；确认没跑在 CPU（看 nvidia-smi 利用率） |
| 评估阶段 KeyError/形状错 | 确认评估与训练用同一环境同一代码版本 |

## 9. 完成定义

6 个 `test_metrics.csv` 到手 → 本地做四组配对分析（real/shuffled/empty/uponly vs cudalstm_a/b，48 站分层）→ E4 两图 → 即凑齐 workshop 论文 Fig 2/Fig 4 的全部数据。
