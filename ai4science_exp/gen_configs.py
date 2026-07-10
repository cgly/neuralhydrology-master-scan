"""Generate the AI4Science-track experiment configs (E1 atom ladder x 3 seeds + downstream ablation).

Groups (identical stations, splits, forcings, targets; see HydroNotes
topics/treescan-lamah-experiment-plan.md):
  a  cudalstm_a       CudaLSTM + LamaH-A (Kratzert recipe: hidden 256, NSE loss)
  b  cudalstm_b       CudaLSTM + LamaH-B (local intermediate forcing, no topology)
  c  treescan_empty   TreeScanLSTM + B, no edges (capacity control)
  d  treescan_shuffled TreeScanLSTM + B, label-permuted tree (topology control)
  e  treescan_real    TreeScanLSTM + B, real river tree
  e2 treescan_real_up TreeScanLSTM + B, real tree, upstream-only (downstream ablation)

Usage: python gen_configs.py [--device mps|cuda:0] [--data-root PATH]
"""
import argparse
from pathlib import Path

BASE = Path(__file__).resolve().parent

COMMON = """train_basin_file: {base}/{basin_file}
validation_basin_file: {base}/{basin_file}
test_basin_file: {base}/{basin_file}

train_start_date: "01/01/1981"
train_end_date: "30/09/2000"
validation_start_date: "01/10/2000"
validation_end_date: "30/09/2003"
test_start_date: "01/10/2003"
test_end_date: "31/12/2017"

dynamic_inputs:
  - prec
  - 2m_temp_mean
  - 2m_temp_max
  - 2m_temp_min
  - surf_net_solar_rad_mean
  - surf_net_therm_rad_mean
  - surf_press
  - 10m_wind_u
  - 10m_wind_v
  - total_et
target_variables:
  - qobs

optimizer: Adam
learning_rate:
  0: 0.001
  15: 0.0005
epochs: 25
seq_length: 365
predict_last_n: 1
clip_gradient_norm: 1.0
device: {device}
validate_every: 5
validate_n_random_basins: 859
metrics:
  - NSE
  - KGE
save_weights_every: 25
seed: {seed}
"""

TREESCAN = """model: treescanlstm
head: regression
hidden_size: 64
output_dropout: 0.4
dataset: lamah_b_stacked
river_edges_file: {base}/edges_{variant}.csv
tree_scan_downstream: {downstream}
tree_static_attributes_file: {data_root}/B_basins_intermediate_all/1_attributes/Catchment_attributes.csv
tree_static_attributes:
  - area_calc
  - elev_mean
  - slope_mean
loss: MSE
batch_size: {batch_size}
"""

CUDALSTM = """model: cudalstm
head: regression
hidden_size: 256
output_dropout: 0.4
dataset: {dataset}
static_attributes:
  - area_calc
  - elev_mean
  - slope_mean
loss: NSE
batch_size: 256
"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="mps")
    parser.add_argument("--data-root", default="/Users/rafael/Downloads/hydroEXP/LamaH-CE-daily/raw")
    parser.add_argument("--stacked-batch-size", type=int, default=8)
    parser.add_argument("--seeds", default="0", help="comma-separated, e.g. 0,1,2")
    parser.add_argument("--edges-prefix", default="edges_donau",
                        help="edge file prefix: edges_donau (608-station Donau) or edges (full 859)")
    parser.add_argument("--basins", default="basins_donau.txt",
                        help="basin list for the per-basin CudaLSTM runs")
    args = parser.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]

    groups = []
    for variant in ["empty", "shuffled", "real"]:
        groups.append((f"treescan_{variant}",
                       TREESCAN.format(base=BASE, variant=f"{args.edges_prefix.split('edges_')[-1] + '_' if args.edges_prefix != 'edges' else ''}{variant}",
                                       downstream=True, data_root=args.data_root,
                                       batch_size=args.stacked_batch_size),
                       "basins_stacked.txt"))
    groups.append(("treescan_real_uponly",
                   TREESCAN.format(base=BASE, variant=f"{args.edges_prefix.split('edges_')[-1] + '_' if args.edges_prefix != 'edges' else ''}real",
                                   downstream=False, data_root=args.data_root,
                                   batch_size=args.stacked_batch_size),
                   "basins_stacked.txt"))
    groups.append(("cudalstm_a", CUDALSTM.format(dataset="lamah_a"), args.basins))
    groups.append(("cudalstm_b", CUDALSTM.format(dataset="lamah_b"), args.basins))

    configs = []
    for name, model_block, basin_file in groups:
        for seed in seeds:
            text = (f"experiment_name: ai4s_{name}_s{seed}\n"
                    f"run_dir: {BASE}/runs\n"
                    f"data_dir: {args.data_root}\n"
                    + model_block
                    + COMMON.format(base=BASE, basin_file=basin_file, device=args.device, seed=seed))
            path = BASE / f"config_{name}_s{seed}.yml"
            path.write_text(text)
            configs.append(path.name)
    (BASE / "config_list.txt").write_text("\n".join(configs) + "\n")
    print(f"{len(configs)} configs written; list in config_list.txt")


if __name__ == "__main__":
    main()
