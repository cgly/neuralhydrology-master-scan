from typing import Dict, List, Union

import pandas as pd
import xarray

from neuralhydrology.datasetzoo import lamah
from neuralhydrology.datasetzoo.basedataset import BaseDataset
from neuralhydrology.datautils import utils as datautils
from neuralhydrology.utils.config import Config


def expand_stacked_names(base_names: List[str], stations: List[str]) -> List[str]:
    """Expand base feature names to station-major stacked names, e.g. prec -> prec#71."""
    return [f"{name}#{station}" for station in stations for name in base_names]


def base_names_of(stacked_names: List[str]) -> List[str]:
    """Recover the unique base feature names from stacked names, preserving order."""
    seen = []
    for name in stacked_names:
        base = name.split("#")[0]
        if base not in seen:
            seen.append(base)
    return seen


class LamaHStacked(BaseDataset):
    """Multi-station LamaH-CE dataset stacked into a single virtual basin.

    NeuralHydrology samples are single-basin time windows, which makes spatial models
    impossible with the standard per-basin datasets. This class works around that constraint
    by exposing the entire station set as ONE virtual basin: every dynamic feature, static
    attribute, and target of every station becomes its own column, named ``{name}#{gauge_id}``
    (station-major order). Spatially-aware models such as TreeScanLSTM reshape these stacked
    columns back into a station dimension internally.

    Usage notes:
    - Set the config argument ``river_edges_file`` to a CSV with LamaH gauge topology
      (columns ``ID``/``NEXTDOWNID`` plus optional numeric reach attributes). The row order
      of this file defines the station order and the station set to load.
    - ``dynamic_inputs``, ``target_variables``, and ``static_attributes`` in the config are
      given as plain base names (e.g. ``prec``, ``qobs``); this class expands them
      automatically on first construction.
    - The basin files must contain exactly one identifier (e.g. the line ``stacked``), since
      the station set is defined by the edges file, not by the basin list.
    - ``dataset`` must be ``lamah_a_stacked``, ``lamah_b_stacked`` or ``lamah_c_stacked``;
      data loading is delegated to the standard LamaH loaders of the corresponding
      sub-dataset. Discharge is normalized to mm per timestep with each station's own area.

    Parameters
    ----------
    cfg : Config
        The run configuration.
    is_train : bool
        Defines if the dataset is used for training or evaluating.
    period : {'train', 'validation', 'test'}
        Defines the period for which the data will be loaded.
    basin : str, optional
        If passed, data for only this (virtual) basin is loaded.
    additional_features : List[Dict[str, pd.DataFrame]], optional
        See BaseDataset.
    id_to_int : Dict[str, int], optional
        See BaseDataset.
    scaler : Dict[str, Union[pd.Series, xarray.DataArray]], optional
        See BaseDataset.
    """

    def __init__(self,
                 cfg: Config,
                 is_train: bool,
                 period: str,
                 basin: str = None,
                 additional_features: List[Dict[str, pd.DataFrame]] = [],
                 id_to_int: Dict[str, int] = {},
                 scaler: Dict[str, Union[pd.Series, xarray.DataArray]] = {}):
        if cfg.river_edges_file is None:
            raise ValueError("LamaHStacked requires the config argument river_edges_file.")

        edges = pd.read_csv(cfg.river_edges_file, sep=None, engine="python")
        gauge_col = next(column for column in edges.columns if column.lower() in ("gauge_id", "id"))
        self._stations = [str(int(value)) for value in edges[gauge_col]]
        self._sub_dataset = cfg.dataset.lower().replace("_stacked", "")

        if cfg.stacked_scaler_basin_file is None:
            self._scaler_stations = self._stations
        else:
            self._scaler_stations = datautils.load_basin_file(cfg.stacked_scaler_basin_file)
            missing = sorted(set(self._scaler_stations) - set(self._stations))
            if missing:
                raise ValueError(
                    "stacked_scaler_basin_file contains stations that are absent from river_edges_file: "
                    f"{missing}")

        if cfg.static_attributes:
            raise ValueError(
                "LamaHStacked does not support static_attributes: a single virtual basin has no "
                "cross-basin variance to normalize. Use tree_static_attributes / "
                "tree_static_attributes_file instead (handled by TreeScanLSTM directly).")

        # Expand base feature names to stacked names once. When a run is evaluated, the config
        # stored in the run directory is already expanded, so expansion must be idempotent.
        if not any("#" in name for name in cfg.target_variables):
            update = {
                "dynamic_inputs": expand_stacked_names(cfg.dynamic_inputs, self._stations),
                "target_variables": expand_stacked_names(cfg.target_variables, self._stations),
            }
            if cfg.clip_targets_to_zero:
                update["clip_targets_to_zero"] = expand_stacked_names(cfg.clip_targets_to_zero, self._stations)
            cfg.update_config(update, dev_mode=True)

        self._base_variables = base_names_of(cfg.target_variables) + base_names_of(cfg.dynamic_inputs_flattened)

        # cache station areas for discharge normalization (same convention as the LamaH class)
        if any(name.startswith("qobs") for name in self._base_variables):
            attributes = lamah.load_lamah_attributes(cfg.data_dir, sub_dataset=self._sub_dataset)
            self._station_area = attributes["area_gov"]

        super(LamaHStacked, self).__init__(cfg=cfg,
                                           is_train=is_train,
                                           period=period,
                                           basin=basin,
                                           additional_features=additional_features,
                                           id_to_int=id_to_int,
                                           scaler=scaler)

    def _load_basin_data(self, basin: str) -> pd.DataFrame:
        """Load and stack forcing and discharge of all stations into one wide DataFrame."""
        temporal_resolution = "1D"
        if self.cfg.use_frequencies:
            from neuralhydrology import utils
            if any(utils.compare_frequencies(freq, "1D") == 1 for freq in self.cfg.use_frequencies):
                temporal_resolution = "1h"

        needs_discharge = any(name.startswith("qobs") for name in self._base_variables)
        frames = []
        for station in self._stations:
            df = lamah.load_lamah_forcing(data_dir=self.cfg.data_dir,
                                          basin=station,
                                          sub_dataset=self._sub_dataset,
                                          temporal_resolution=temporal_resolution)
            if needs_discharge:
                discharge = lamah.load_lamah_discharge(data_dir=self.cfg.data_dir,
                                                       basin=station,
                                                       temporal_resolution=temporal_resolution,
                                                       normalize_discharge=False)
                df["qobs"] = lamah._normalize_discharge(ser=discharge["qobs"],
                                                        area=self._station_area.loc[station],
                                                        temporal_resolution=temporal_resolution)
            frames.append(df.rename(columns={column: f"{column}#{station}" for column in df.columns}))
        return pd.concat(frames, axis=1)

    def _load_attributes(self) -> pd.DataFrame:
        """Stack the static attributes of all stations into one row per virtual basin."""
        attributes = lamah.load_lamah_attributes(self.cfg.data_dir,
                                                 sub_dataset=self._sub_dataset,
                                                 basins=self._stations)
        stacked = {}
        for station in self._stations:
            for name, value in attributes.loc[station].items():
                stacked[f"{name}#{station}"] = value
        return pd.DataFrame(stacked, index=self.basins)

    def _setup_normalization(self, xr: xarray.Dataset):
        """Calculate LamaH-style shared scalers for stacked time-series features.

        In the standard LamaH dataset, a base feature such as ``prec`` is one xarray
        variable with dimensions ``basin`` and ``date``. Consequently, BaseDataset
        computes one mean/std from all training basins and timesteps.

        In this stacked dataset, the same values are stored in separate variables
        (``prec#71``, ``prec#72``, ...). BaseDataset's default implementation would
        therefore calculate one scaler per station. Here we pool all station-specific
        variables belonging to the same base feature and assign the shared statistics
        back to every station column. Set ``stacked_scaler_basin_file`` to the
        standard LamaH training basin file and use the same training period to obtain
        the same statistics; if it is omitted, all stations are used to fit the scaler.
        """
        feature_center = xr.mean(skipna=True)
        feature_scale = xr.std(skipna=True)

        station_set = set(self._stations)
        scaler_station_set = set(self._scaler_stations)
        grouped_features = {}
        for feature in xr.data_vars:
            base, separator, station = feature.rpartition("#")
            if separator and station in station_set:
                grouped_features.setdefault(base, []).append(feature)

        pooled_values = {}
        for base, features in grouped_features.items():
            scaler_features = [feature for feature in features if feature.rpartition("#")[2] in scaler_station_set]
            if not scaler_features:
                raise ValueError(f"No scaler stations are available for stacked feature '{base}'.")
            values = xr[scaler_features].to_array(dim="stacked_station_feature")
            pooled_values[base] = values
            center = values.mean(skipna=True)
            scale = values.std(skipna=True)
            for feature in features:
                feature_center[feature] = center
                feature_scale[feature] = scale

        # Apply custom normalization with the same semantics as BaseDataset, but a
        # base name applies jointly to all of its station-specific stacked columns.
        for configured_feature, specifications in self.cfg.custom_normalization.items():
            if configured_feature in grouped_features:
                features = grouped_features[configured_feature]
                values = pooled_values[configured_feature]
            elif configured_feature in xr.data_vars:
                features = [configured_feature]
                values = xr[configured_feature]
            else:
                raise KeyError(f"Custom normalization feature '{configured_feature}' is not available in the data.")

            for key, value in specifications.items():
                if key == "centering":
                    if value is None or value.lower() == "none":
                        center = 0.0
                    elif value.lower() == "median":
                        center = values.median(skipna=True)
                    elif value.lower() == "min":
                        center = values.min(skipna=True)
                    elif value.lower() == "mean":
                        center = values.mean(skipna=True)
                    else:
                        raise ValueError(f"Unknown centering method {value}")
                    for feature in features:
                        feature_center[feature] = center
                elif key == "scaling":
                    if value is None or value.lower() == "none":
                        scale = 1.0
                    elif value.lower() == "minmax":
                        scale = values.max(skipna=True) - values.min(skipna=True)
                    elif value.lower() == "std":
                        scale = values.std(skipna=True)
                    else:
                        raise ValueError(f"Unknown scaling method {value}")
                    for feature in features:
                        feature_scale[feature] = scale
                else:
                    raise ValueError("Unknown dict key. Use 'centering' and/or 'scaling' for each feature.")

        self.scaler["xarray_feature_center"] = feature_center
        self.scaler["xarray_feature_scale"] = feature_scale
