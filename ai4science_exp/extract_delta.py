"""E4-light: extract learned per-edge Δ from a trained TreeScanLSTM run and test its physics.

For a sample of test-period days, records Δ_e (mean over hidden channels) for every river
edge during the upstream scan, stratifies by the source station's observed flow level
(normalized qobs terciles), and correlates Δ with reach attributes.

Physics predictions (see HydroNotes concepts/lamah-network-tau-statistics.md):
  P-a  Δ correlates positively with reach length dist_hdn (travel-time prior).
  P-b  Δ_high-flow < Δ_low-flow per edge (flood celerity ~ (5/3)v -> shorter travel time).
  Caveat: at daily resolution single-edge timing is sub-grid, so weak correlations are
  expected BY PHYSICS; the main validation belongs to the hourly extension (E6).

Usage:
  python extract_delta.py --run-dir runs/ai4s_treescan_real_s0_<ts> [--epoch 25]
                          [--max-days 200] [--device cpu]
"""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr, wilcoxon

from neuralhydrology.datasetzoo import get_dataset
from neuralhydrology.datautils.utils import load_scaler
from neuralhydrology.modelzoo import get_model
from neuralhydrology.utils.config import Config


def latest_epoch(run_dir: Path) -> int:
    epochs = [int(m.group(1)) for p in run_dir.glob("model_epoch*.pt")
              if (m := re.search(r"model_epoch(\d+)\.pt", p.name))]
    if not epochs:
        raise FileNotFoundError(f"no model_epoch*.pt under {run_dir}")
    return max(epochs)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--epoch", type=int, default=None)
    parser.add_argument("--max-days", type=int, default=200)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    run_dir = args.run_dir.resolve()
    cfg = Config(run_dir / "config.yml")
    cfg.update_config({"device": args.device}, dev_mode=True)

    # dataset first: LamaHStacked expands the stacked feature names on the cfg (idempotent)
    dataset = get_dataset(cfg, is_train=False, period="test", scaler=load_scaler(run_dir))
    model = get_model(cfg).to(args.device)
    epoch = args.epoch or latest_epoch(run_dir)
    state = torch.load(run_dir / f"model_epoch{epoch:03d}.pt", map_location=args.device)
    model.load_state_dict(state)
    model.eval()
    print(f"loaded epoch {epoch} | stations {model.n_stations} | edges {model.edge_source.numel()}")

    scan = model.upstream_scan
    src_all = model.edge_source.long()
    edge_attrs = model.edge_attributes
    levels = model.edge_level_up

    day_indices = np.linspace(0, len(dataset) - 1, min(args.max_days, len(dataset)), dtype=int)
    deltas, flows = [], []  # per day: [E] mean-channel delta, [E] source-station normalized qobs
    for index in day_indices:
        sample = dataset[int(index)]
        batch = {"x_d": {k: v.unsqueeze(0).to(args.device) for k, v in sample["x_d"].items()}}

        # replicate the forward pass up to the encoder states at the prediction timestep
        x_d = torch.cat([torch.cat([batch["x_d"][name] for name in group], dim=-1).unsqueeze(2)
                         for group in model._dynamic_keys], dim=2)
        b, t, n, _ = x_d.shape
        if model.n_static > 0:
            x_s = model.static_features.view(1, 1, n, model.n_static)
            x_d = torch.cat([x_d, x_s.expand(b, t, -1, -1)], dim=-1)
        enc, _ = model.encoder(x_d.permute(0, 2, 1, 3).reshape(b * n, t, -1))
        flat = enc.reshape(b, n, t, -1)[:, :, -1, :]  # states at prediction time: [1, N, H]

        # replicate the upstream level loop, recording per-edge delta
        routed = flat
        day_delta = torch.zeros(src_all.numel())
        for level in range(int(levels.min()), int(levels.max()) + 1):
            selected = levels == level
            if not bool(selected.any()):
                continue
            sources = src_all[selected]
            targets = model.edge_target.long()[selected]
            incoming = routed[:, sources]
            delta = F.softplus(scan.state_to_delta(incoming) + scan.attr_to_delta(edge_attrs[selected]))
            day_delta[selected] = delta.mean(dim=-1)[0].cpu()
            decay = torch.exp(-delta * torch.exp(scan.a_log))
            routed = routed.index_add(1, targets, decay * incoming)
        deltas.append(day_delta.numpy())

        y = sample["y"][-1]  # normalized targets at prediction day: [N]
        flows.append(y[src_all.cpu()].numpy())

    deltas = np.stack(deltas)   # [days, E]
    flows = np.stack(flows)     # [days, E], NaN where source unobserved

    # per-edge flow-stratified delta
    edges_table = pd.read_csv(cfg.river_edges_file, sep=None, engine="python")
    edges_table = edges_table[edges_table[edges_table.columns[1]] > 0].reset_index(drop=True)
    rows = []
    for e in range(deltas.shape[1]):
        q = flows[:, e]
        d = deltas[:, e]
        valid = np.isfinite(q)
        row = {"edge": e, "delta_mean": float(d.mean())}
        if valid.sum() >= 30:
            lo, hi = np.nanquantile(q[valid], [0.3, 0.7])
            row["delta_lowflow"] = float(d[valid][q[valid] <= lo].mean())
            row["delta_highflow"] = float(d[valid][q[valid] >= hi].mean())
        rows.append(row)
    result = pd.DataFrame(rows)
    for col in ["dist_hdn", "elev_diff", "strm_slope"]:
        if col in edges_table.columns:
            result[col] = edges_table[col].to_numpy()[: len(result)]

    out = args.output or run_dir / f"delta_physics_epoch{epoch}.csv"
    result.to_csv(out, index=False)

    print("\n== P-a: Δ vs reach attributes (Spearman) ==")
    for col in ["dist_hdn", "elev_diff", "strm_slope"]:
        if col in result:
            rho, p = spearmanr(result["delta_mean"], result[col], nan_policy="omit")
            print(f"  delta_mean vs {col}: rho={rho:+.3f} (p={p:.1e})")
    both = result.dropna(subset=["delta_lowflow", "delta_highflow"]) if "delta_lowflow" in result else pd.DataFrame()
    if len(both) >= 10:
        diff = both["delta_highflow"] - both["delta_lowflow"]
        stat, p = wilcoxon(diff)
        print(f"\n== P-b: flow dependence (n={len(both)} edges) ==")
        print(f"  median(Δ_high − Δ_low) = {diff.median():+.4f} | Δ_high < Δ_low on {(diff<0).mean():.0%} of edges | wilcoxon p={p:.1e}")
    print(f"\nper-edge table -> {out}")


if __name__ == "__main__":
    main()
