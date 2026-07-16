from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from neuralhydrology.modelzoo.basemodel import BaseModel
from neuralhydrology.modelzoo.head import get_head
from neuralhydrology.datautils import utils as datautils
from neuralhydrology.utils.config import Config

_GAUGE_COLUMNS = ["gauge_id", "id", "ID"]
_DOWNSTREAM_COLUMNS = ["next_down_id", "NEXTDOWNID", "nextdownid", "downstream_id"]


def _find_column(columns, candidates) -> str:
    lookup = {column.lower(): column for column in columns}
    for candidate in candidates:
        if candidate.lower() in lookup:
            return lookup[candidate.lower()]
    raise ValueError(f"None of the candidate columns {candidates} found in {list(columns)}")


def read_river_edges(edges_file) -> Tuple[List[str], np.ndarray, np.ndarray]:
    """Read a river-network edge file into station order, edge index, and edge attributes.

    The CSV must contain a gauge-id column and a downstream-id column (LamaH convention:
    ``ID``/``NEXTDOWNID``). Any additional numeric columns (e.g. reach length ``dist_hdn``,
    ``elev_diff``, ``strm_slope``) are used as edge attributes that condition the travel-time
    discretization. The row order of the file defines the station order used to stack features,
    so the same file must be passed to the LamaHStacked dataset and this model.

    Returns
    -------
    Tuple[List[str], np.ndarray, np.ndarray]
        Station ids in file order, edge index of shape [2, n_edges] (upstream -> downstream,
        as indices into the station list), and z-normalized edge attributes [n_edges, n_attrs].
    """
    table = pd.read_csv(edges_file, sep=None, engine="python")
    gauge_col = _find_column(table.columns, _GAUGE_COLUMNS)
    down_col = _find_column(table.columns, _DOWNSTREAM_COLUMNS)

    stations = [str(int(value)) for value in table[gauge_col]]
    station_to_index = {station: index for index, station in enumerate(stations)}

    attr_cols = [
        column for column in table.columns
        if column not in (gauge_col, down_col) and pd.api.types.is_numeric_dtype(table[column])
    ]

    sources, targets, attributes = [], [], []
    for row_index, value in enumerate(table[down_col]):
        if pd.isna(value) or int(value) <= 0:
            continue
        downstream = str(int(value))
        if downstream not in station_to_index:
            continue
        sources.append(row_index)
        targets.append(station_to_index[downstream])
        attributes.append([float(table[column].iloc[row_index]) for column in attr_cols])

    edge_index = np.asarray([sources, targets], dtype=np.int64)
    if edge_index.size == 0:
        edge_index = np.empty((2, 0), dtype=np.int64)
    edge_attributes = np.asarray(attributes, dtype=np.float32).reshape(len(sources), len(attr_cols))
    if edge_attributes.size:
        mean = edge_attributes.mean(axis=0, keepdims=True)
        std = edge_attributes.std(axis=0, keepdims=True)
        std[std == 0] = 1.0
        edge_attributes = (edge_attributes - mean) / std
    return stations, edge_index, edge_attributes


def _edge_levels(edge_index: np.ndarray, n_nodes: int, upstream: bool) -> np.ndarray:
    """Assign each edge a processing level so the tree scan can run level-parallel.

    For the upstream pass (information flows source -> target), the level of an edge is the
    height of its target node above the leaves; edges into higher nodes are processed later,
    guaranteeing every tributary state is final before it is propagated further downstream.
    For the downstream pass the recurrence runs root -> leaf, so levels follow node depth.
    """
    children = [[] for _ in range(n_nodes)]
    parent = [-1] * n_nodes
    for source, target in edge_index.T:
        children[target].append(int(source))
        parent[int(source)] = int(target)

    if upstream:
        height = [-1] * n_nodes

        def node_height(node: int) -> int:
            stack = [node]
            order = []
            while stack:
                current = stack.pop()
                if height[current] >= 0:
                    continue
                pending = [child for child in children[current] if height[child] < 0]
                if pending:
                    stack.append(current)
                    stack.extend(pending)
                else:
                    height[current] = 1 + max((height[child] for child in children[current]), default=-1)
                    order.append(current)
            return height[node]

        for node in range(n_nodes):
            node_height(node)
        return np.asarray([height[int(target)] for target in edge_index[1]], dtype=np.int64)

    depth = [-1] * n_nodes
    for node in range(n_nodes):
        # walk up to the first node with known depth (or the root), then resolve downwards
        chain = []
        current = node
        while depth[current] < 0 and parent[current] >= 0:
            chain.append(current)
            current = parent[current]
        if depth[current] < 0:
            depth[current] = 0
        for member in reversed(chain):
            depth[member] = depth[parent[member]] + 1
    return np.asarray([depth[int(source)] for source in edge_index[0]], dtype=np.int64)


def subtree_total_areas(edge_index: np.ndarray, local_areas: np.ndarray) -> np.ndarray:
    """Total upstream area per node: local intermediate area summed over the full subtree.

    Computed bottom-up in the same level order as the upstream scan, so every source's
    subtotal is final before it is added to its target."""
    totals = local_areas.astype(np.float64).copy()
    if edge_index.size == 0:
        return totals
    levels = _edge_levels(edge_index, len(local_areas), upstream=True)
    for level in range(levels.min(), levels.max() + 1):
        selected = levels == level
        np.add.at(totals, edge_index[1][selected], totals[edge_index[0][selected]])
    return totals


class _TreeScan(nn.Module):
    """One directed selective-SSM scan over the river tree (the Idea-2 core).

    Along every edge the state is decayed by ``Ā_e = exp(-Δ_e * exp(A_log))`` — the exact
    discretization of a diagonal linear SSM. The step size Δ_e is not an abstract quantity:
    it is parameterized from static reach attributes (length, slope: the travel-time prior)
    plus the incoming state (flow-dependent celerity, i.e. Mamba-style selectivity):

        Δ_e = softplus(W_attr · edge_attrs + W_state · r_source + b)
        r_target += Ā_e ⊙ r_source        (processed level by level, leaves to root)

    Multi-hop propagation therefore multiplies decays along the flow path, which is the
    tree-structured analogue of Mamba's cumulative transition product.
    """

    def __init__(self, hidden_size: int, n_edge_attributes: int):
        super().__init__()
        self.state_to_delta = nn.Linear(hidden_size, hidden_size)
        self.attr_to_delta = nn.Linear(max(n_edge_attributes, 1), hidden_size)
        self.a_log = nn.Parameter(torch.zeros(hidden_size))

    def forward(self, states, edge_source, edge_target, edge_level, edge_attributes,
                edge_weight=None, node_weight=None):
        """states: [batch, n_nodes, hidden]; returns routed states of the same shape.

        With ``node_weight`` (local ratio l_v) and ``edge_weight`` (area ratio w_e) the
        recurrence becomes the mass-balance convex combination
        ``r_v = l_v*h_v + sum_c w_e * decay_e * r_c``; without them it is the uniform sum."""
        routed = states if node_weight is None else states * node_weight.view(1, -1, 1)
        if edge_source.numel() == 0:
            return routed
        for level in range(int(edge_level.min()), int(edge_level.max()) + 1):
            selected = edge_level == level
            if not bool(selected.any()):
                continue
            sources = edge_source[selected]
            targets = edge_target[selected]
            incoming = routed[:, sources]
            delta = F.softplus(self.state_to_delta(incoming) + self.attr_to_delta(edge_attributes[selected]))
            decay = torch.exp(-delta * torch.exp(self.a_log))
            contribution = decay * incoming
            if edge_weight is not None:
                contribution = contribution * edge_weight[selected].view(1, -1, 1)
            routed = routed.index_add(1, targets, contribution)
        return routed


class TreeScanLSTM(BaseModel):
    """LSTM encoder per station + travel-time tree scan over the river network.

    This model implements a spatially-aware rainfall-runoff model on the gauge tree of a
    river network. It expects stacked multi-station samples as produced by the LamaHStacked
    dataset (features and targets named ``{name}#{gauge_id}``, station order defined by the
    ``river_edges_file``). Each station is first encoded independently by a shared LSTM;
    the hidden states are then routed through the river tree by two directed selective-SSM
    scans (upstream aggregation = flow routing; optional downstream pass = context/implicit
    assimilation, disabled via ``tree_scan_downstream: False``). Fusion scales are
    zero-initialized, so at initialization the model is exactly the local per-station model.

    Config requirements: ``river_edges_file`` (see read_river_edges), ``head: regression``.

    Parameters
    ----------
    cfg : Config
        The run configuration.
    """
    module_parts = ['encoder', 'upstream_scan', 'downstream_scan', 'upstream_out', 'downstream_out',
                    'upstream_gate', 'downstream_gate', 'head']

    def __init__(self, cfg: Config):
        super(TreeScanLSTM, self).__init__(cfg=cfg)

        if cfg.head.lower() != "regression":
            raise NotImplementedError("TreeScanLSTM currently only supports the regression head.")
        if cfg.river_edges_file is None:
            raise ValueError("TreeScanLSTM requires the config argument river_edges_file.")

        stations, edge_index, edge_attributes = read_river_edges(cfg.river_edges_file)
        self._stations = stations
        self.n_stations = len(stations)

        self._dynamic_keys = self._grouped_feature_names(cfg.dynamic_inputs, "dynamic_inputs")
        self.n_dynamic = len(self._dynamic_keys[0])
        static_features = self._load_static_features(cfg)
        self.n_static = static_features.shape[1]
        self.register_buffer("static_features", torch.from_numpy(static_features))
        if self.output_size % self.n_stations != 0:
            raise ValueError("Number of target variables must be a multiple of the number of stations.")
        self._n_out_per_station = self.output_size // self.n_stations

        # mass-balance area weights for the upstream scan (tree_scan_area_weighted)
        if cfg.tree_scan_area_weighted:
            local_areas = self._load_station_areas(cfg)
            total_areas = subtree_total_areas(edge_index, local_areas)
            edge_weight = (total_areas[edge_index[0]] / total_areas[edge_index[1]]).astype(np.float32)
            local_weight = (local_areas / total_areas).astype(np.float32)
            # append first-order mixing variables as (z-scored) edge attributes for the delta nets
            area_features = np.stack([np.log(edge_weight + 1e-8),
                                      np.log(total_areas[edge_index[0]].astype(np.float32) + 1e-8)], axis=1)
            if area_features.size:
                mean = area_features.mean(axis=0, keepdims=True)
                std = area_features.std(axis=0, keepdims=True)
                std[std == 0] = 1.0
                area_features = (area_features - mean) / std
            edge_attributes = np.concatenate([edge_attributes, area_features.astype(np.float32)], axis=1)
        else:
            edge_weight = np.ones(edge_index.shape[1], dtype=np.float32)
            local_weight = np.ones(self.n_stations, dtype=np.float32)

        self.register_buffer("edge_source", torch.from_numpy(edge_index[0]))
        self.register_buffer("edge_target", torch.from_numpy(edge_index[1]))
        self.register_buffer("edge_attributes", torch.from_numpy(edge_attributes))
        self.register_buffer("edge_weight_up", torch.from_numpy(edge_weight))
        self.register_buffer("local_weight_up", torch.from_numpy(local_weight))
        self.register_buffer("edge_level_up", torch.from_numpy(_edge_levels(edge_index, self.n_stations, upstream=True)))
        self.register_buffer("edge_level_down", torch.from_numpy(_edge_levels(edge_index, self.n_stations, upstream=False)))

        self.encoder = nn.LSTM(input_size=self.n_dynamic + self.n_static,
                               hidden_size=cfg.hidden_size,
                               batch_first=True)

        n_edge_attributes = edge_attributes.shape[1]
        self.upstream_scan = _TreeScan(cfg.hidden_size, n_edge_attributes)
        self.upstream_out = nn.Linear(cfg.hidden_size, cfg.hidden_size)
        self.upstream_scale = nn.Parameter(torch.zeros(1))
        self.downstream_scan = _TreeScan(cfg.hidden_size, n_edge_attributes)
        self.downstream_out = nn.Linear(cfg.hidden_size, cfg.hidden_size)
        self.downstream_scale = nn.Parameter(torch.zeros(1))

        # per-station fusion gates conditioned on static attributes (constant 0.5 when no statics)
        gate_in = max(self.n_static, 1)
        self.upstream_gate = nn.Sequential(nn.Linear(gate_in, 16), nn.Tanh(), nn.Linear(16, 1))
        self.downstream_gate = nn.Sequential(nn.Linear(gate_in, 16), nn.Tanh(), nn.Linear(16, 1))

        self.dropout = nn.Dropout(p=cfg.output_dropout)
        self.head = get_head(cfg=cfg, n_in=cfg.hidden_size, n_out=self._n_out_per_station)

    def _load_station_areas(self, cfg: Config) -> np.ndarray:
        """Raw per-station intermediate catchment areas (area_calc) for the mass-balance weights."""
        if cfg.tree_static_attributes_file is None:
            raise ValueError("tree_scan_area_weighted requires tree_static_attributes_file with an "
                             "'area_calc' column (e.g. LamaH Catchment_attributes.csv).")
        table = pd.read_csv(cfg.tree_static_attributes_file, sep=None, engine="python")
        id_col = _find_column(table.columns, _GAUGE_COLUMNS)
        area_col = _find_column(table.columns, ["area_calc", "area_gov", "area"])
        table.index = [str(int(value)) for value in table[id_col]]
        areas = table.loc[self._stations, area_col].astype(float).to_numpy()
        if (areas <= 0).any() or np.isnan(areas).any():
            raise ValueError("tree_scan_area_weighted: station areas must be positive and non-NaN.")
        return areas

    def _load_static_features(self, cfg: Config) -> np.ndarray:
        """Load static attributes with the same normalization as standard LamaH.

        Static attributes of the virtual stacked basin cannot use the standard basin-attribute
        pipeline (no cross-basin variance), so they are loaded here as model constants.

        Standard LamaH sorts attribute names, computes pandas column means and sample
        standard deviations (``ddof=1``) across training basins, and only then casts the
        normalized values to float32. ``stacked_scaler_basin_file`` selects the same
        training stations used by standard LamaH; if omitted, all graph stations are used.
        """
        if not cfg.tree_static_attributes:
            return np.empty((self.n_stations, 0), dtype=np.float32)
        if cfg.tree_static_attributes_file is None:
            raise ValueError("tree_static_attributes requires tree_static_attributes_file.")
        table = pd.read_csv(cfg.tree_static_attributes_file, sep=None, engine="python")
        id_col = _find_column(table.columns, _GAUGE_COLUMNS)
        table.index = [str(int(value)) for value in table[id_col]]
        attribute_names = sorted(cfg.tree_static_attributes)
        features = table.loc[self._stations, attribute_names].astype(float)

        if cfg.stacked_scaler_basin_file is None:
            scaler_stations = self._stations
        else:
            scaler_stations = datautils.load_basin_file(cfg.stacked_scaler_basin_file)
            missing = sorted(set(scaler_stations) - set(table.index))
            if missing:
                raise ValueError(
                    "stacked_scaler_basin_file contains stations that are missing from "
                    f"tree_static_attributes_file: {missing}")
        scaler_features = table.loc[scaler_stations, attribute_names].astype(float)

        # Use exactly the same sanity checks and pandas defaults as BaseDataset.
        datautils.attributes_sanity_check(scaler_features)
        means = scaler_features.mean()
        stds = scaler_features.std()  # pandas default ddof=1, identical to standard LamaH
        normalized = (features - means) / stds
        return normalized.to_numpy(dtype=np.float32)

    def _grouped_feature_names(self, names: List[str], label: str) -> List[List[str]]:
        """Split stacked feature names into per-station groups, validating station-major order."""
        grouped = []
        for station in self._stations:
            suffix = f"#{station}"
            group = [name for name in names if name.endswith(suffix)]
            if not group:
                raise ValueError(
                    f"Config {label} contains no features for station {station}. Expected stacked names "
                    f"like 'prec#{station}' as produced by the LamaHStacked dataset.")
            grouped.append(group)
        if len(set(len(group) for group in grouped)) != 1:
            raise ValueError(f"Config {label} has an unequal number of features per station.")
        return grouped

    def forward(self, data: dict[str, torch.Tensor | dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        """Perform a forward pass on the TreeScanLSTM model.

        Parameters
        ----------
        data : dict[str, torch.Tensor | dict[str, torch.Tensor]]
            Dictionary, containing input features as key-value pairs. Dynamic inputs must be the
            stacked multi-station features produced by the LamaHStacked dataset.

        Returns
        -------
        Dict[str, torch.Tensor]
            Model outputs as a dictionary.
                - `y_hat`: model predictions of shape [batch size, sequence length, n_stations *
                  n_targets_per_station], ordered station-major to match the stacked target variables.
        """
        # [batch, seq, n_stations, n_dynamic], assembled in the station-major config order
        x_d = torch.cat(
            [torch.cat([data['x_d'][name] for name in group], dim=-1).unsqueeze(2) for group in self._dynamic_keys],
            dim=2)
        batch_size, seq_length, _, _ = x_d.shape

        if self.n_static > 0:
            x_s = self.static_features.view(1, 1, self.n_stations, self.n_static)
            x_d = torch.cat([x_d, x_s.expand(batch_size, seq_length, -1, -1)], dim=-1)

        # shared per-station temporal encoder
        encoder_input = x_d.permute(0, 2, 1, 3).reshape(batch_size * self.n_stations, seq_length, -1)
        encoder_output, _ = self.encoder(encoder_input)
        hidden = encoder_output.reshape(batch_size, self.n_stations, seq_length, -1)

        # per-station fusion gates from (constant) static attributes
        if self.n_static > 0:
            gate_input = self.static_features
        else:
            gate_input = torch.zeros(self.n_stations, 1, device=self.upstream_scale.device,
                                     dtype=self.upstream_scale.dtype)
        gate_up = torch.sigmoid(self.upstream_gate(gate_input)).view(1, self.n_stations, 1)
        gate_down = torch.sigmoid(self.downstream_gate(gate_input)).view(1, self.n_stations, 1)

        # tree scans, vectorized over (batch, time)
        flat = hidden.permute(0, 2, 1, 3).reshape(batch_size * seq_length, self.n_stations, -1)
        fused = flat
        routed_up = self.upstream_scan(flat, self.edge_source, self.edge_target, self.edge_level_up,
                                       self.edge_attributes,
                                       edge_weight=self.edge_weight_up, node_weight=self.local_weight_up)
        fused = fused + self.upstream_scale * gate_up * self.upstream_out(routed_up)
        if self.cfg.tree_scan_downstream:
            routed_down = self.downstream_scan(flat, self.edge_target, self.edge_source, self.edge_level_down,
                                               self.edge_attributes)
            fused = fused + self.downstream_scale * gate_down * self.downstream_out(routed_down)

        fused = fused.reshape(batch_size, seq_length, self.n_stations, -1)
        prediction = self.head(self.dropout(fused))
        # [batch, seq, n_stations, n_out_per_station] -> station-major flat targets
        y_hat = prediction['y_hat'].reshape(batch_size, seq_length, self.output_size)
        return {'y_hat': y_hat}
