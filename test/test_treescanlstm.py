"""Tests for the TreeScanLSTM model and its river-tree scan."""
import numpy as np
import pandas as pd
import pytest
import torch

from neuralhydrology.datasetzoo.lamahstacked import base_names_of, expand_stacked_names
from neuralhydrology.modelzoo.treescanlstm import TreeScanLSTM, read_river_edges, subtree_total_areas
from neuralhydrology.utils.config import Config


@pytest.fixture
def chain_edges_file(tmp_path):
    """River chain 1 -> 2 -> 3 (station 1 is the headwater, 3 the outlet)."""
    edges = pd.DataFrame({
        "ID": [1, 2, 3],
        "NEXTDOWNID": [2, 3, 0],
        "dist_hdn": [12.0, 30.0, 0.0],
    })
    path = tmp_path / "edges.csv"
    edges.to_csv(path, index=False)
    return path


def _make_config(edges_file, downstream=True):
    stations = ["1", "2", "3"]
    base_dynamic = ["prec", "tmean"]
    return Config({
        "experiment_name": "test_treescan",
        "model": "treescanlstm",
        "head": "regression",
        "hidden_size": 8,
        "output_dropout": 0.0,
        "dynamic_inputs": expand_stacked_names(base_dynamic, stations),
        "target_variables": expand_stacked_names(["qobs"], stations),
        "river_edges_file": str(edges_file),
        "tree_scan_downstream": downstream,
    })


def _make_data(batch_size=2, seq_length=5, n_stations=3, n_dynamic=2, seed=0):
    generator = torch.Generator().manual_seed(seed)
    stations = ["1", "2", "3"]
    base_dynamic = ["prec", "tmean"]
    x_d = {}
    for station in stations[:n_stations]:
        for name in base_dynamic[:n_dynamic]:
            x_d[f"{name}#{station}"] = torch.randn(batch_size, seq_length, 1, generator=generator)
    return {"x_d": x_d}


def test_read_river_edges_chain(chain_edges_file):
    stations, edge_index, edge_attributes = read_river_edges(chain_edges_file)

    assert stations == ["1", "2", "3"]
    assert edge_index.tolist() == [[0, 1], [1, 2]]  # 1->2 and 2->3, outlet edge dropped
    assert edge_attributes.shape == (2, 1)
    assert abs(edge_attributes.mean()) < 1e-6  # z-normalized


def test_forward_shapes(chain_edges_file):
    torch.manual_seed(0)
    model = TreeScanLSTM(cfg=_make_config(chain_edges_file))
    prediction = model(_make_data())

    assert prediction["y_hat"].shape == (2, 5, 3)
    assert torch.isfinite(prediction["y_hat"]).all()


def test_zero_initialized_scales_match_local_model(chain_edges_file):
    """At init the fusion scales are zero, so the tree must have no influence."""
    torch.manual_seed(0)
    model = TreeScanLSTM(cfg=_make_config(chain_edges_file))
    data = _make_data()

    with torch.no_grad():
        baseline = model(data)["y_hat"]
        model.edge_source = model.edge_source[:0]
        model.edge_target = model.edge_target[:0]
        model.edge_level_up = model.edge_level_up[:0]
        model.edge_level_down = model.edge_level_down[:0]
        model.edge_attributes = model.edge_attributes[:0]
        without_edges = model(data)["y_hat"]

    assert torch.allclose(baseline, without_edges, atol=1e-6)


def test_upstream_scan_is_causal_on_the_tree(chain_edges_file):
    """With only the upstream pass active, downstream stations must not affect upstream ones."""
    torch.manual_seed(0)
    model = TreeScanLSTM(cfg=_make_config(chain_edges_file, downstream=False))
    with torch.no_grad():
        model.upstream_scale.fill_(0.7)

    data = _make_data(seed=0)
    perturbed = _make_data(seed=0)
    for name in ["prec#3", "tmean#3"]:  # perturb the outlet station only
        perturbed["x_d"][name] = perturbed["x_d"][name] + 1.0

    with torch.no_grad():
        y_base = model(data)["y_hat"]
        y_perturbed = model(perturbed)["y_hat"]

    delta = (y_perturbed - y_base).abs().amax(dim=(0, 1))
    assert delta[0] < 1e-6  # headwater 1 unaffected
    assert delta[1] < 1e-6  # midstream 2 unaffected
    assert delta[2] > 1e-4  # outlet 3 affected

    # perturbing the headwater must reach every downstream station
    perturbed_up = _make_data(seed=0)
    for name in ["prec#1", "tmean#1"]:
        perturbed_up["x_d"][name] = perturbed_up["x_d"][name] + 1.0
    with torch.no_grad():
        y_perturbed_up = model(perturbed_up)["y_hat"]
    delta_up = (y_perturbed_up - y_base).abs().amax(dim=(0, 1))
    assert (delta_up > 1e-4).all()


def test_tree_scan_matches_manual_decay_product(chain_edges_file):
    """With constant Δ the chain routing must equal h_c + Ā h_b + Ā² h_a."""
    torch.manual_seed(0)
    model = TreeScanLSTM(cfg=_make_config(chain_edges_file))
    scan = model.upstream_scan
    with torch.no_grad():
        scan.state_to_delta.weight.zero_()
        scan.attr_to_delta.weight.zero_()
        scan.attr_to_delta.bias.zero_()
        scan.state_to_delta.bias.fill_(1.0)
        scan.a_log.zero_()
    delta = torch.nn.functional.softplus(torch.tensor(1.0))
    decay = torch.exp(-delta)

    states = torch.randn(4, 3, 8)
    routed = scan(states, model.edge_source, model.edge_target, model.edge_level_up, model.edge_attributes)

    expected_root = states[:, 2] + decay * states[:, 1] + decay ** 2 * states[:, 0]
    assert torch.allclose(routed[:, 0], states[:, 0], atol=1e-6)
    assert torch.allclose(routed[:, 1], states[:, 1] + decay * states[:, 0], atol=1e-6)
    assert torch.allclose(routed[:, 2], expected_root, atol=1e-5)


def test_gradients_reach_scan_parameters(chain_edges_file):
    torch.manual_seed(0)
    model = TreeScanLSTM(cfg=_make_config(chain_edges_file))
    with torch.no_grad():
        model.upstream_scale.fill_(0.5)

    prediction = model(_make_data())["y_hat"]
    prediction.sum().backward()

    assert model.upstream_scan.a_log.grad is not None
    assert torch.isfinite(model.upstream_scan.a_log.grad).all()
    assert model.upstream_scan.a_log.grad.abs().sum() > 0


def test_static_attributes_from_file(chain_edges_file, tmp_path):
    attributes = pd.DataFrame({
        "ID": [3, 1, 2],  # deliberately shuffled: rows must be aligned by station id
        "elev_mean": [500.0, 1500.0, 1000.0],
        "area_calc": [300.0, 20.0, 120.0],
    })
    attributes_file = tmp_path / "attributes.csv"
    attributes.to_csv(attributes_file, index=False)

    cfg = _make_config(chain_edges_file)
    cfg.update_config({
        "tree_static_attributes_file": str(attributes_file),
        "tree_static_attributes": ["elev_mean", "area_calc"],
    }, dev_mode=True)
    torch.manual_seed(0)
    model = TreeScanLSTM(cfg=cfg)

    assert model.static_features.shape == (3, 2)
    # z-scored across stations and aligned to station order 1, 2, 3 despite shuffled rows
    elev = model.static_features[:, 0]
    assert elev[0] > elev[1] > elev[2]  # station 1 has the highest elevation
    assert abs(model.static_features.mean().item()) < 1e-6
    prediction = model(_make_data())
    assert prediction["y_hat"].shape == (2, 5, 3)


@pytest.fixture
def confluence_setup(tmp_path):
    """Two tributaries (1, 2) joining station 3, plus mainstem 3 -> 4."""
    edges = pd.DataFrame({
        "ID": [1, 2, 3, 4],
        "NEXTDOWNID": [3, 3, 4, 0],
        "dist_hdn": [10.0, 20.0, 30.0, 0.0],
    })
    edges_file = tmp_path / "edges.csv"
    edges.to_csv(edges_file, index=False)
    attributes = pd.DataFrame({
        "ID": [1, 2, 3, 4],
        "elev_mean": [1500.0, 1200.0, 900.0, 600.0],
        "area_calc": [20.0, 30.0, 50.0, 100.0],
    })
    attributes_file = tmp_path / "attributes.csv"
    attributes.to_csv(attributes_file, index=False)
    return edges_file, attributes_file


def _make_area_config(edges_file, attributes_file, stations, downstream=True):
    base_dynamic = ["prec", "tmean"]
    return Config({
        "experiment_name": "test_treescan_area",
        "model": "treescanlstm",
        "head": "regression",
        "hidden_size": 8,
        "output_dropout": 0.0,
        "dynamic_inputs": expand_stacked_names(base_dynamic, stations),
        "target_variables": expand_stacked_names(["qobs"], stations),
        "river_edges_file": str(edges_file),
        "tree_scan_downstream": downstream,
        "tree_scan_area_weighted": True,
        "tree_static_attributes_file": str(attributes_file),
        "tree_static_attributes": ["elev_mean", "area_calc"],
    })


def test_subtree_total_areas_confluence():
    # 1 -> 3, 2 -> 3, 3 -> 4 with local areas [20, 30, 50, 100]
    edge_index = np.asarray([[0, 1, 2], [2, 2, 3]])
    totals = subtree_total_areas(edge_index, np.asarray([20.0, 30.0, 50.0, 100.0]))
    assert totals.tolist() == [20.0, 30.0, 100.0, 200.0]


def test_area_weights_form_convex_combination(confluence_setup):
    edges_file, attributes_file = confluence_setup
    torch.manual_seed(0)
    model = TreeScanLSTM(cfg=_make_area_config(edges_file, attributes_file, ["1", "2", "3", "4"]))

    # every station: local ratio + incoming edge ratios == 1 exactly
    for node in range(model.n_stations):
        incoming = model.edge_weight_up[model.edge_target == node]
        assert torch.isclose(model.local_weight_up[node] + incoming.sum(), torch.tensor(1.0), atol=1e-6)
    # headwaters carry full local weight
    assert torch.isclose(model.local_weight_up[0], torch.tensor(1.0))
    assert torch.isclose(model.local_weight_up[1], torch.tensor(1.0))
    # confluence: w(1->3)=20/100, w(2->3)=30/100, l(3)=50/100; mainstem: w(3->4)=100/200
    assert torch.allclose(model.edge_weight_up, torch.tensor([0.2, 0.3, 0.5]), atol=1e-6)
    # area features appended to the edge attributes for the delta nets (1 original + 2 area)
    assert model.edge_attributes.shape == (3, 3)


def test_area_weighted_scan_matches_manual_algebra(confluence_setup):
    """Constant decay: r_4 = l4*h4 + w34*d*(l3*h3 + w13*d*h1 + w23*d*h2)."""
    edges_file, attributes_file = confluence_setup
    torch.manual_seed(0)
    model = TreeScanLSTM(cfg=_make_area_config(edges_file, attributes_file, ["1", "2", "3", "4"]))
    scan = model.upstream_scan
    with torch.no_grad():
        scan.state_to_delta.weight.zero_()
        scan.attr_to_delta.weight.zero_()
        scan.attr_to_delta.bias.zero_()
        scan.state_to_delta.bias.fill_(1.0)
        scan.a_log.zero_()
    d = torch.exp(-torch.nn.functional.softplus(torch.tensor(1.0)))

    states = torch.randn(2, 4, 8)
    routed = scan(states, model.edge_source, model.edge_target, model.edge_level_up,
                  model.edge_attributes, edge_weight=model.edge_weight_up,
                  node_weight=model.local_weight_up)

    h1, h2, h3, h4 = states[:, 0], states[:, 1], states[:, 2], states[:, 3]
    r3 = 0.5 * h3 + 0.2 * d * h1 + 0.3 * d * h2
    r4 = 0.5 * h4 + 0.5 * d * r3
    assert torch.allclose(routed[:, 0], h1, atol=1e-6)
    assert torch.allclose(routed[:, 2], r3, atol=1e-5)
    assert torch.allclose(routed[:, 3], r4, atol=1e-5)


def test_area_weighted_model_zero_init_and_shapes(confluence_setup):
    edges_file, attributes_file = confluence_setup
    torch.manual_seed(0)
    model = TreeScanLSTM(cfg=_make_area_config(edges_file, attributes_file, ["1", "2", "3", "4"]))
    data = _make_data(n_stations=4)
    data["x_d"].update({f"{n}#4": torch.randn(2, 5, 1) for n in ["prec", "tmean"]})

    with torch.no_grad():
        baseline = model(data)["y_hat"]
        model.edge_source = model.edge_source[:0]
        model.edge_target = model.edge_target[:0]
        model.edge_level_up = model.edge_level_up[:0]
        model.edge_level_down = model.edge_level_down[:0]
        model.edge_attributes = model.edge_attributes[:0]
        model.edge_weight_up = model.edge_weight_up[:0]
        without_edges = model(data)["y_hat"]

    assert baseline.shape == (2, 5, 4)
    # zero-init scales: with local_weight != 1 the routed branch differs, but gamma=0 kills it
    assert torch.allclose(baseline, without_edges, atol=1e-6)


def test_stacked_name_helpers():
    stations = ["10", "20"]
    stacked = expand_stacked_names(["prec", "qobs"], stations)
    assert stacked == ["prec#10", "qobs#10", "prec#20", "qobs#20"]
    assert base_names_of(stacked) == ["prec", "qobs"]
