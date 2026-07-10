from typing import Dict, List, Union

import pandas as pd
import xarray

from neuralhydrology.datasetzoo import lamah
from neuralhydrology.datasetzoo.basedataset import BaseDataset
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
