"""Generate AI4Science experiment configs (round-aware).

Round 1 (atom ladder, done): treescan_{empty,shuffled,real,real_uponly} + cudalstm_{a,b}.
Round 2 (floor fix + mass-balance scan): parameters aligned with CudaLSTM-B (hidden 256,
dropout 0.4), raised step budget (epochs 50, batch 16), and the area-weighted convex scan:
  treescan_empty          floor calibration (no edges, area off)
  treescan_shuffled       topology control on the area-weighted scan
  treescan_real           area-weighted convex scan (main)
  treescan_real_uniform   uniform-sum scan (isolates the mass-balance change)

Usage examples:
  # round 2 on the server:
  python gen_configs.py --device cuda:0 --data-root $DATA --tag _r2
  # reproduce round 1:
  python gen_configs.py --groups treescan_empty,treescan_shuffled,treescan_real,treescan_real_uponly,cudalstm_a,cudalstm_b \
      --stacked-hidden 64 --epochs 25 --stacked-batch-size 32 --no-area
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
{lr_schedule}
epochs: {epochs}
seq_length: 365
predict_last_n: 1
clip_gradient_norm: 1.0
device: {device}
validate_every: 5
validate_n_random_basins: 859
metrics:
  - NSE
  - KGE
save_weights_every: {epochs}
seed: {seed}
"""

TREESCAN = """model: treescanlstm
head: regression
hidden_size: {hidden}
output_dropout: 0.4
dataset: lamah_b_stacked
river_edges_file: {base}/edges_{variant}.csv
tree_scan_downstream: {downstream}
tree_scan_area_weighted: {area}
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

DEFAULT_GROUPS = "treescan_empty,treescan_shuffled,treescan_real,treescan_real_uniform"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="mps")
    parser.add_argument("--data-root", default="/Users/rafael/Downloads/hydroEXP/LamaH-CE-daily/raw")
    parser.add_argument("--stacked-batch-size", type=int, default=16)
    parser.add_argument("--stacked-hidden", type=int, default=256, help="aligned with CudaLSTM-B")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--seeds", default="0", help="comma-separated, e.g. 0,1,2")
    parser.add_argument("--edges-prefix", default="edges_donau")
    parser.add_argument("--basins", default="basins_donau.txt")
    parser.add_argument("--groups", default=DEFAULT_GROUPS)
    parser.add_argument("--tag", default="_r2", help="suffix for config filenames and experiment names")
    parser.add_argument("--no-area", action="store_true", help="disable area weighting everywhere (round-1 behavior)")
    args = parser.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]
    prefix = args.edges_prefix.split("edges_")[-1] + "_" if args.edges_prefix != "edges" else ""

    def treescan(variant, area, downstream=True):
        return TREESCAN.format(base=BASE, variant=f"{prefix}{variant}", downstream=downstream,
                               area=(False if args.no_area else area), data_root=args.data_root,
                               hidden=args.stacked_hidden, batch_size=args.stacked_batch_size)

    registry = {
        "treescan_empty": (treescan("empty", area=False), "basins_stacked.txt"),
        "treescan_shuffled": (treescan("shuffled", area=True), "basins_stacked.txt"),
        "treescan_real": (treescan("real", area=True), "basins_stacked.txt"),
        "treescan_real_uniform": (treescan("real", area=False), "basins_stacked.txt"),
        "treescan_real_uponly": (treescan("real", area=True, downstream=False), "basins_stacked.txt"),
        "cudalstm_a": (CUDALSTM.format(dataset="lamah_a"), args.basins),
        "cudalstm_b": (CUDALSTM.format(dataset="lamah_b"), args.basins),
    }

    mid, late = args.epochs * 3 // 5, args.epochs * 4 // 5
    lr_schedule = f"  0: 0.001\n  {mid}: 0.0005\n  {late}: 0.00025"

    configs = []
    for name in args.groups.split(","):
        model_block, basin_file = registry[name.strip()]
        for seed in seeds:
            text = (f"experiment_name: ai4s_{name}_s{seed}{args.tag}\n"
                    f"run_dir: {BASE}/runs\n"
                    f"data_dir: {args.data_root}\n"
                    + model_block
                    + COMMON.format(base=BASE, basin_file=basin_file, device=args.device,
                                    seed=seed, epochs=args.epochs, lr_schedule=lr_schedule))
            path = BASE / f"config_{name}_s{seed}{args.tag}.yml"
            path.write_text(text)
            configs.append(path.name)
    (BASE / "config_list.txt").write_text("\n".join(configs) + "\n")
    print(f"{len(configs)} configs written; list in config_list.txt")


if __name__ == "__main__":
    main()
