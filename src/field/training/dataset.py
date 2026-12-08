"""Lazy complete-unit batches with source-only spatial kNN context."""
from __future__ import annotations
from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
from field.common.io import sha256
from field.common.features import (DEFAULT_STAGE_ORDER, default_stage_time_map,
    make_time_features, slice_center_rms_spatial, knn_mean_context)
from ._unit_levels import canonical_unit_level, matches_unit_level


def require_training_ready(manifest_dir):
    """Reject prepared views whose numerical filtering removed a required split."""
    marker = Path(manifest_dir) / 'COMPLETE.json'
    if marker.is_file():
        report = json.loads(marker.read_text())
        if report.get('training_ready') is False or report.get('status') == 'no_usable_units':
            raise ValueError('Transport preparation is not training-ready; inspect excluded_numerical_units.json and missing_splits')


def _integer(value, name, minimum=0):
    """Validate integer options without truncating fractional values."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f'{name} must be an integer >= {minimum}')
    return int(value)


def _index_array(values, size, name):
    """Validate nonempty one-dimensional integer indices before indexing."""
    values = np.asarray(values)
    if values.ndim != 1 or not len(values) or values.dtype.kind not in 'iu':
        raise ValueError(f'{name} must contain nonempty one-dimensional integer indices')
    if values.min() < 0 or values.max() >= size:
        raise IndexError(f'{name} contains an invalid index')
    return values.astype(np.int64, copy=False)


class CachedFlowDataset:
    """Reconstruct UOT endpoints lazily; sample units uniformly per FM batch."""

    def __init__(
        self,
        uot_dir: str | Path,
        splits: list[str],
        unit_levels: list[str] | None = None,
        stage_time_gamma: float = 0.6,
        time_fourier_bands: int = 4,
        units_per_epoch: int = 0,
        spatial_coordinate_mode: str = "global_zscore",
        source_context_mode: str = "cluster",
        stage_order=None,
        stage_time_map=None,
        normalization_path=None,
        frames_dir=None,
        section_loader=None,
        knn_context_k=32,
    ):
        self.root = Path(uot_dir)
        self.frames_dir = Path(frames_dir) if frames_dir else None
        self.section_loader = section_loader
        self.knn_context_k = _integer(knn_context_k, 'knn_context_k', 2)
        _integer(units_per_epoch, 'units_per_epoch')
        _integer(time_fourier_bands, 'time_fourier_bands')
        if not np.isfinite(stage_time_gamma) or stage_time_gamma <= 0:
            raise ValueError('stage_time_gamma must be finite and positive')
        if not splits or not set(splits) <= {'train', 'val'}:
            raise ValueError('FM datasets require train/val splits')
        manifest = pd.read_csv(self.root / "fm_input_manifest.csv", dtype=str)
        required = {'split', 'pair_id', 'unit_id', 'unit_level', 'pair_file',
                    'source_cache_file', 'target_cache_file', 'T1_stage', 'T2_stage',
                    'n_T1', 'n_T2', 'n_pairs'}
        if not required.issubset(manifest.columns):
            raise ValueError(f'FM input manifest missing columns: {sorted(required-set(manifest.columns))}')
        if manifest.unit_id.isna().any() or manifest.unit_id.duplicated().any():
            raise ValueError('FM unit IDs must be nonmissing and unique')
        manifest = manifest.loc[
            manifest["split"].astype(str).isin(list(map(str, splits)))
        ]
        if unit_levels is not None:
            requested_levels = {canonical_unit_level(level) for level in unit_levels}
            manifest = manifest.loc[
                manifest["unit_level"].map(
                    lambda value: any(matches_unit_level(value, level) for level in requested_levels)
                )
            ]
        self.manifest = manifest.reset_index(drop=True)
        if self.manifest.empty:
            raise ValueError(
                f"No cached UOT units for splits={splits}, unit_levels={unit_levels}"
            )
        self.manifest.unit_level.map(canonical_unit_level)
        for name in ['n_T1', 'n_T2', 'n_pairs']:
            values = pd.to_numeric(self.manifest[name], errors='coerce').to_numpy(dtype=float)
            if not np.isfinite(values).all() or (values < 1).any() or (values != np.floor(values)).any():
                raise ValueError(f'{name} must contain positive integer counts')
        with np.load(normalization_path or self.root / "normalization.npz", allow_pickle=False) as norm:
            self.q_mean = norm["q_mean"].astype(np.float32)
            self.q_std = norm["q_std"].astype(np.float32)
            self.spatial_mean = norm["spatial_mean"].astype(np.float32)
            self.spatial_std = norm["spatial_std"].astype(np.float32)
        if self.q_mean.shape != (512,) or self.q_std.shape != (512,) or not np.isfinite(self.q_mean).all() or not np.isfinite(self.q_std).all() or np.any(self.q_std <= 0):
            raise ValueError("Invalid 512-D molecular normalization")
        if (self.spatial_mean.shape != (2,) or self.spatial_std.shape != (2,)
                or not np.isfinite(self.spatial_mean).all() or not np.isfinite(self.spatial_std).all()
                or np.any(self.spatial_std <= 0)):
            raise ValueError('Invalid two-dimensional spatial normalization')
        if spatial_coordinate_mode not in {"global_zscore", "slice_center_rms"}:
            raise ValueError(f"Unknown spatial_coordinate_mode={spatial_coordinate_mode!r}")
        self.spatial_coordinate_mode = str(spatial_coordinate_mode)
        if source_context_mode not in {"unit", "cluster"}:
            raise ValueError(f"Unknown source_context_mode={source_context_mode!r}")
        self.source_context_mode = str(source_context_mode)

        self.stage_values = list(DEFAULT_STAGE_ORDER if stage_order is None else stage_order)
        if len(self.stage_values) < 2 or len(set(self.stage_values)) != len(self.stage_values):
            raise ValueError('Stage order must contain at least two unique stages')
        self.stage_time_map = dict(default_stage_time_map(stage_time_gamma, self.stage_values)
                                   if stage_time_map is None else stage_time_map)
        if not set(self.stage_values).issubset(self.stage_time_map):
            raise ValueError('Stage time map is missing ordered stages')
        times = [self.stage_time_map[s] for s in self.stage_values]
        if not np.isfinite(times).all() or not np.all(np.diff(times) > 0):
            raise ValueError("Stage order and times must be unique and strictly increasing")
        self.stage_to_id = {stage: index for index, stage in enumerate(self.stage_values)}
        self.time_fourier_bands = int(time_fourier_bands)
        self._states: dict[str, np.ndarray] = {}
        self._pair_indices: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._file_hashes = {}
        self._validated_pair_files = set()
        self._source_gene_means: dict[int, np.ndarray] = {}
        self._source_slice_contexts: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._device_states: dict[str, torch.Tensor] = {}
        self._device_source_gene_means: torch.Tensor | None = None
        self._device_source_context_means: dict[str, torch.Tensor] = {}
        self._device_source_cell_context_index: dict[str, torch.Tensor] = {}
        self._device_cache_device: torch.device | None = None
        self.units = []
        for index, row in self.manifest.iterrows():
            t1_stage = str(row.T1_stage)
            t2_stage = str(row.T2_stage)
            if t1_stage not in self.stage_time_map or t2_stage not in self.stage_time_map:
                raise KeyError(f"Unknown stage in {t1_stage}->{t2_stage}")
            t1_time = self.stage_time_map[t1_stage]
            t2_time = self.stage_time_map[t2_stage]
            self.units.append(
                {
                    "manifest_index": int(index),
                    "unit_id": str(row.unit_id),
                    "pair_file": str(row.pair_file),
                    "source_cache_file": str(row.source_cache_file),
                    "target_cache_file": str(row.target_cache_file),
                    "time_features": make_time_features(
                        t1_time, t2_time, self.time_fourier_bands
                    ),
                    "delta_time": np.float32(t2_time - t1_time),
                    "growth": np.float32(
                        np.log((float(row.n_T2) + 1.0) / (float(row.n_T1) + 1.0))
                    ),
                    "t1_stage_id": self.stage_to_id[t1_stage],
                    "t2_stage_id": self.stage_to_id[t2_stage],
                    "unit_level_id": 1 if canonical_unit_level(row.unit_level) == "whole_slice" else 0,
                }
            )
        self.state_dim = 514
        self.gene_latent_dim = self.state_dim - 2
        self.time_feature_dim = len(self.units[0]["time_features"])
        self.num_units = len(self.units)
        self.total_pairs = int(self.manifest["n_pairs"].astype(int).sum())
        self.units_per_epoch = (
            int(units_per_epoch) if int(units_per_epoch) > 0 else self.num_units
        )
        print(
            f"[cached-FM] splits={splits} units={self.num_units} "
            f"pairs={self.total_pairs} units_per_epoch={self.units_per_epoch} "
            f"state_dim={self.state_dim} time_dim={self.time_feature_dim} "
            f"spatial_coordinate_mode={self.spatial_coordinate_mode} "
            f"source_context_mode={self.source_context_mode}",
            flush=True,
        )

    def __len__(self) -> int:
        return self.units_per_epoch

    def _arrays(self, cache_file):
        if self.section_loader is not None:
            return self.section_loader(cache_file, ["spatial", "embedding"])
        with np.load(cache_file, allow_pickle=False) as data:
            return {key: data[key] for key in ("spatial", "embedding")}

    def _state(self, cache_file: str) -> np.ndarray:
        if cache_file not in self._states:
            cache = self._arrays(cache_file)
            xy, q = np.asarray(cache['spatial']), np.asarray(cache['embedding'])
            if xy.ndim != 2 or xy.shape[1] != 2 or not len(xy) or q.shape != (len(xy), 512):
                raise ValueError(f'Invalid spatial/embedding cache shapes: {xy.shape}, {q.shape}')
            if self.frames_dir is not None:
                frame = json.loads((self.frames_dir / (Path(cache_file).stem + ".json")).read_text())
                spatial = (np.asarray(cache["spatial"], np.float64) - np.asarray(frame["center"])) / float(frame["rms"])
            elif self.spatial_coordinate_mode == "slice_center_rms":
                spatial = slice_center_rms_spatial(cache["spatial"])
            else:
                spatial = (np.asarray(cache["spatial"], np.float32)-self.spatial_mean)/self.spatial_std
            embedding = (np.asarray(cache["embedding"], np.float32)-self.q_mean)/self.q_std
            state = np.concatenate([spatial, embedding], axis=1).astype(np.float32)
            if state.shape[1] != self.state_dim or not np.isfinite(state).all():
                raise ValueError(f"Invalid state cache {cache_file}: {state.shape}")
            self._states[cache_file] = state
        return self._states[cache_file]

    def _indices(self, pair_file: str) -> tuple[np.ndarray, np.ndarray]:
        if pair_file not in self._pair_indices:
            metadata_path = Path(pair_file).with_suffix('.json')
            metadata = json.loads(metadata_path.read_text()) if metadata_path.is_file() else {}
            if 'input_signature' in metadata:
                from field.transport import load_transport_cache
                load_transport_cache(pair_file, input_identity=metadata['input_identity'],
                                     protocol=metadata['transport_protocol'])
                for unit in self.units:
                    if unit['pair_file'] == pair_file:
                        for side in ['source', 'target']:
                            cache = unit[side+'_cache_file']
                            if cache not in self._file_hashes:
                                self._file_hashes[cache] = sha256(cache)
                            if self._file_hashes[cache] != metadata['input_identity'][side+'_embedding']:
                                raise ValueError(f'{side} encoder cache differs from transport provenance')
            with np.load(pair_file, allow_pickle=False) as pair:
                if pair["source_obs_index"].dtype.kind not in "iu" or pair["target_obs_index"].dtype.kind not in "iu":
                    raise ValueError(f"Transport indices must be integers: {pair_file}")
                source = pair["source_obs_index"].astype(np.int64)
                target = pair["target_obs_index"].astype(np.int64)
            if source.shape != target.shape or source.ndim != 1 or not len(source):
                raise ValueError(f"Invalid pair indices: {pair_file}")
            if source.min() < 0 or target.min() < 0:
                raise IndexError(f"Negative source/target cell index in {pair_file}")
            self._pair_indices[pair_file] = (source, target)
        source, target = self._pair_indices[pair_file]
        if pair_file not in self._validated_pair_files:
            for unit in self.units:
                if unit["pair_file"] == pair_file:
                    if source.max() >= len(self._state(unit["source_cache_file"])) or target.max() >= len(self._state(unit["target_cache_file"])):
                        raise IndexError(f"Out-of-bounds source/target cell index in {pair_file}")
                    row = self.manifest.iloc[unit['manifest_index']]
                    if len(source) != int(row.n_pairs):
                        raise ValueError(f'Transport pair count differs from manifest: {pair_file}')
            self._validated_pair_files.add(pair_file)
        return source, target

    def source_gene_mean(self, unit_index: int) -> np.ndarray:
        """Mean normalized 512-D source embedding over unique source cells."""
        unit_index = int(unit_index)
        if unit_index not in self._source_gene_means:
            unit = self.units[unit_index]
            source_index, _ = self._indices(unit["pair_file"])
            unique_source_index = np.unique(source_index)
            source_gene = self._state(unit["source_cache_file"])[
                unique_source_index, 2:
            ]
            mean = source_gene.mean(axis=0, dtype=np.float64).astype(np.float32)
            if mean.shape != (512,) or not np.isfinite(mean).all():
                raise ValueError(
                    f"Invalid source gene mean for unit {unit['unit_id']}: {mean.shape}"
                )
            self._source_gene_means[unit_index] = mean
        return self._source_gene_means[unit_index]

    def source_slice_cluster_context(self, cache_file):
        """Full-source 32-neighbor means, before OT/eligibility subsetting."""
        if cache_file not in self._source_slice_contexts:
            spatial = np.asarray(self._arrays(cache_file)["spatial"], np.float32)
            context = knn_mean_context(spatial, self._state(cache_file)[:, 2:], self.knn_context_k)
            self._source_slice_contexts[cache_file] = (context, np.arange(len(context), dtype=np.int64))
        return self._source_slice_contexts[cache_file]

    def prepare_device_cache(
        self,
        device: str | torch.device,
        shared_states: dict[str, torch.Tensor] | None = None,
        preload_pair_indices: bool = True,
    ) -> dict[str, torch.Tensor]:
        """Cache normalized section states and source contexts on the requested GPU."""
        target_device = torch.device(device)
        if target_device.type != "cuda":
            raise ValueError("Device-resident FM cache currently requires CUDA")
        if shared_states is not None:
            self._device_states = shared_states
        self._device_cache_device = target_device

        cache_files = sorted(
            {
                unit[key]
                for unit in self.units
                for key in ("source_cache_file", "target_cache_file")
            }
        )
        loaded_bytes = 0
        for index, cache_file in enumerate(cache_files, start=1):
            if cache_file not in self._device_states:
                state = torch.from_numpy(self._state(cache_file)).to(target_device)
                self._device_states[cache_file] = state
                loaded_bytes += state.numel() * state.element_size()
            if index == 1 or index % 10 == 0 or index == len(cache_files):
                print(
                    f"[cached-FM GPU cache] states={index}/{len(cache_files)} "
                    f"shared_total={len(self._device_states)} "
                    f"new_gib={loaded_bytes / 1024**3:.3f}",
                    flush=True,
                )

        if preload_pair_indices:
            for index, unit in enumerate(self.units, start=1):
                self._indices(unit["pair_file"])
                if index == 1 or index % 500 == 0 or index == len(self.units):
                    print(
                        f"[cached-FM CPU index cache] units={index}/{len(self.units)}",
                        flush=True,
                    )
        source_gene_means = np.stack(
            [self.source_gene_mean(index) for index in range(self.num_units)], axis=0
        )
        self._device_source_gene_means = torch.from_numpy(source_gene_means).to(
            target_device
        )
        print(
            f"[cached-FM context] source_gene_means={tuple(source_gene_means.shape)} "
            "definition=mean(normalized_q[unique_source_cells])",
            flush=True,
        )
        if self.source_context_mode == "cluster":
            source_files = sorted(
                {unit["source_cache_file"] for unit in self.units}
            )
            context_bytes = 0
            for cache_file in source_files:
                means, cell_context_index = self.source_slice_cluster_context(cache_file)
                device_means = torch.from_numpy(means).to(target_device)
                device_index = torch.from_numpy(cell_context_index).to(target_device)
                self._device_source_context_means[cache_file] = device_means
                self._device_source_cell_context_index[cache_file] = device_index
                context_bytes += (
                    device_means.numel() * device_means.element_size()
                    + device_index.numel() * device_index.element_size()
                )
            print(
                f"[cached-FM aligned context] source_slices={len(source_files)} "
                f"device_mib={context_bytes / 1024**2:.3f} "
                "definition=full_T1_spatial_knn_mean",
                flush=True,
            )
        return self._device_states

    def unit_pair_count(self, unit_index: int) -> int:
        """Return the number of cached UOT pairs for one training unit."""

        unit_index = _integer(unit_index, 'unit_index')
        if unit_index >= self.num_units:
            raise IndexError('Invalid UOT unit index')
        unit = self.units[unit_index]
        source, _ = self._indices(unit["pair_file"])
        return int(len(source))

    def unit_pair_batch(
        self,
        unit_index: int,
        pair_positions: np.ndarray,
        rng=None,
    ) -> dict[str, torch.Tensor]:
        """Materialize selected cached pairs from one UOT unit."""

        unit_index = _integer(unit_index, 'unit_index')
        if unit_index >= self.num_units:
            raise IndexError(f"Invalid UOT unit index: {unit_index}")
        unit = self.units[unit_index]
        source_index, target_index = self._indices(unit["pair_file"])
        pair_positions = _index_array(pair_positions, len(source_index), 'pair_positions')
        source_state = self._state(unit["source_cache_file"])
        target_state = self._state(unit["target_cache_file"])
        z0 = source_state[source_index[pair_positions]].astype(np.float32, copy=False)
        z1 = target_state[target_index[pair_positions]].astype(np.float32, copy=False)
        random = np.random if rng is None else rng
        flow_time = random.random((len(pair_positions), 1)).astype(np.float32)
        zt = ((1.0 - flow_time) * z0 + flow_time * z1).astype(np.float32)
        time_features = np.repeat(
            unit["time_features"][None, :], len(pair_positions), axis=0
        )
        delta_time = np.full(
            (len(pair_positions), 1), unit["delta_time"], dtype=np.float32
        )
        growth = np.full(
            (len(pair_positions), 1), unit["growth"], dtype=np.float32
        )
        result = {
            "z0": torch.from_numpy(z0),
            "z1": torch.from_numpy(z1),
            "zt": torch.from_numpy(zt),
            "t": torch.from_numpy(flow_time),
            "time_features": torch.from_numpy(time_features),
            "target_ds": torch.from_numpy(z1[:, :2] - z0[:, :2]),
            "target_dq": torch.from_numpy(z1[:, 2:] - z0[:, 2:]),
            "target_growth": torch.from_numpy(growth),
            "delta_time": torch.from_numpy(delta_time),
            "t1_stage_id": torch.full(
                (len(pair_positions),), unit["t1_stage_id"], dtype=torch.int64
            ),
            "t2_stage_id": torch.full(
                (len(pair_positions),), unit["t2_stage_id"], dtype=torch.int64
            ),
            "cluster_id": torch.full(
                (len(pair_positions),), unit_index, dtype=torch.int64
            ),
            "unit_level_id": torch.full(
                (len(pair_positions),), unit["unit_level_id"], dtype=torch.int64
            ),
        }
        if self.source_context_mode == "unit":
            result["source_cluster_mean"] = torch.from_numpy(
                self.source_gene_mean(unit_index)[None, :].copy()
            )
        else:
            context_means, cell_context_index = self.source_slice_cluster_context(
                unit["source_cache_file"]
            )
            edge_context = cell_context_index[source_index[pair_positions]]
            used_context, local_context = np.unique(
                edge_context, return_inverse=True
            )
            result.update(
                {
                    "source_cluster_mean": torch.from_numpy(
                        context_means[used_context].copy()
                    ),
                    "source_context_index": torch.from_numpy(
                        local_context.astype(np.int64, copy=False)
                    ),
                    "source_context_unit_index": torch.zeros(
                        len(used_context), dtype=torch.int64
                    ),
                }
            )
        return result

    def complete_unit_batch(
        self,
        unit_indices: np.ndarray,
        rng=None,
    ) -> dict[str, torch.Tensor | int]:
        """Materialize every cached UOT pair for several units at once."""

        unit_indices = _index_array(unit_indices, self.num_units, 'unit_indices')
        pair_counts = [self.unit_pair_count(int(index)) for index in unit_indices]
        if len(set(pair_counts)) != 1:
            raise ValueError(f"Complete cluster batches require equal pair counts: {pair_counts}")
        pairs_per_unit = int(pair_counts[0])
        n_units = int(len(unit_indices))
        n_rows = n_units * pairs_per_unit
        random = np.random if rng is None else rng

        zt = np.empty((n_rows, self.state_dim), dtype=np.float32)
        time_features = np.empty((n_rows, self.time_feature_dim), dtype=np.float32)
        target_ds = np.empty((n_rows, 2), dtype=np.float32)
        target_dq = np.empty((n_rows, 512), dtype=np.float32)
        target_growth = np.empty((n_rows, 1), dtype=np.float32)
        delta_time = np.empty((n_rows, 1), dtype=np.float32)
        flow_time = random.random((n_rows, 1)).astype(np.float32)
        t1_stage_id = np.empty(n_rows, dtype=np.int64)
        t2_stage_id = np.empty(n_rows, dtype=np.int64)
        unit_level_id = np.empty(n_rows, dtype=np.int64)
        source_cluster_mean = (
            np.empty((n_units, 512), dtype=np.float32)
            if self.source_context_mode == "unit"
            else None
        )
        context_tables: list[np.ndarray] = []
        context_units: list[np.ndarray] = []
        edge_context_index = np.empty(n_rows, dtype=np.int64)

        for batch_index, raw_index in enumerate(unit_indices):
            unit_index = int(raw_index)
            unit = self.units[unit_index]
            source_index, target_index = self._indices(unit["pair_file"])
            source_state = self._state(unit["source_cache_file"])[source_index]
            target_state = self._state(unit["target_cache_file"])[target_index]
            start = batch_index * pairs_per_unit
            stop = start + pairs_per_unit
            rows = slice(start, stop)
            local_t = flow_time[rows]
            zt[rows] = (1.0 - local_t) * source_state + local_t * target_state
            target_ds[rows] = target_state[:, :2] - source_state[:, :2]
            target_dq[rows] = target_state[:, 2:] - source_state[:, 2:]
            time_features[rows] = unit["time_features"]
            target_growth[rows, 0] = unit["growth"]
            delta_time[rows, 0] = unit["delta_time"]
            t1_stage_id[rows] = unit["t1_stage_id"]
            t2_stage_id[rows] = unit["t2_stage_id"]
            unit_level_id[rows] = unit["unit_level_id"]
            if self.source_context_mode == "unit":
                source_cluster_mean[batch_index] = self.source_gene_mean(unit_index)
            else:
                means, cell_context_index = self.source_slice_cluster_context(
                    unit["source_cache_file"]
                )
                used_context, local_context = np.unique(
                    cell_context_index[source_index], return_inverse=True
                )
                offset = sum(len(table) for table in context_tables)
                context_tables.append(means[used_context].copy())
                context_units.append(
                    np.full(len(used_context), batch_index, dtype=np.int64)
                )
                edge_context_index[rows] = local_context + offset

        result = {
            "zt": torch.from_numpy(zt),
            "t": torch.from_numpy(flow_time),
            "time_features": torch.from_numpy(time_features),
            "target_ds": torch.from_numpy(target_ds),
            "target_dq": torch.from_numpy(target_dq),
            "target_growth": torch.from_numpy(target_growth),
            "delta_time": torch.from_numpy(delta_time),
            "t1_stage_id": torch.from_numpy(t1_stage_id),
            "t2_stage_id": torch.from_numpy(t2_stage_id),
            "unit_level_id": torch.from_numpy(unit_level_id),
            "n_units": n_units,
            "pairs_per_unit": pairs_per_unit,
        }
        if self.source_context_mode == "unit":
            result["source_cluster_mean"] = torch.from_numpy(source_cluster_mean)
        else:
            result.update(
                {
                    "source_cluster_mean": torch.from_numpy(
                        np.concatenate(context_tables, axis=0)
                    ),
                    "source_context_index": torch.from_numpy(edge_context_index),
                    "source_context_unit_index": torch.from_numpy(
                        np.concatenate(context_units)
                    ),
                }
            )
        return result

    def complete_unit_batch_device(
        self,
        unit_indices: np.ndarray,
        device: str | torch.device,
        rng=None,
    ) -> dict[str, torch.Tensor | int]:
        """Materialize a complete cluster batch directly on the cached GPU."""
        target_device = torch.device(device)
        if self._device_cache_device != target_device or not self._device_states:
            raise RuntimeError(
                "GPU state cache is not prepared; call prepare_device_cache first"
            )
        unit_indices = _index_array(unit_indices, self.num_units, 'unit_indices')
        pair_counts = [self.unit_pair_count(int(index)) for index in unit_indices]
        if len(set(pair_counts)) != 1:
            raise ValueError(
                f"Complete cluster batches require equal pair counts: {pair_counts}"
            )

        pairs_per_unit = int(pair_counts[0])
        n_units = int(len(unit_indices))
        n_rows = n_units * pairs_per_unit
        random = np.random if rng is None else rng
        # Preserve the original NumPy RNG protocol while moving the expensive
        # endpoint gather, interpolation, and displacement construction to CUDA.
        flow_time = torch.from_numpy(
            random.random((n_rows, 1)).astype(np.float32)
        ).to(target_device)
        zt = torch.empty(
            (n_rows, self.state_dim), dtype=torch.float32, device=target_device
        )
        time_features = torch.empty(
            (n_rows, self.time_feature_dim), dtype=torch.float32, device=target_device
        )
        target_ds = torch.empty((n_rows, 2), dtype=torch.float32, device=target_device)
        target_dq = torch.empty((n_rows, 512), dtype=torch.float32, device=target_device)
        target_growth = torch.empty((n_rows, 1), dtype=torch.float32, device=target_device)
        delta_time = torch.empty((n_rows, 1), dtype=torch.float32, device=target_device)
        t1_stage_id = torch.empty(n_rows, dtype=torch.int64, device=target_device)
        t2_stage_id = torch.empty(n_rows, dtype=torch.int64, device=target_device)
        unit_level_id = torch.empty(n_rows, dtype=torch.int64, device=target_device)
        if self._device_source_gene_means is None:
            raise RuntimeError("Source gene mean cache is not prepared")
        context_tables: list[torch.Tensor] = []
        context_units: list[torch.Tensor] = []
        edge_context_index = (
            torch.empty(n_rows, dtype=torch.int64, device=target_device)
            if self.source_context_mode == "cluster"
            else None
        )
        if self.source_context_mode == "cluster" and (
            not self._device_source_context_means
            or not self._device_source_cell_context_index
        ):
            raise RuntimeError("Aligned source context cache is not prepared")

        for batch_index, raw_index in enumerate(unit_indices):
            unit_index = int(raw_index)
            unit = self.units[unit_index]
            source_index, target_index = self._indices(unit["pair_file"])
            source_index_gpu = torch.from_numpy(source_index).to(target_device)
            target_index_gpu = torch.from_numpy(target_index).to(target_device)
            source_state = self._device_states[unit["source_cache_file"]].index_select(
                0, source_index_gpu
            )
            target_state = self._device_states[unit["target_cache_file"]].index_select(
                0, target_index_gpu
            )
            displacement = target_state - source_state
            start = batch_index * pairs_per_unit
            stop = start + pairs_per_unit
            rows = slice(start, stop)
            zt[rows] = source_state + flow_time[rows] * displacement
            target_ds[rows] = displacement[:, :2]
            target_dq[rows] = displacement[:, 2:]
            time_features[rows] = torch.as_tensor(
                unit["time_features"], dtype=torch.float32, device=target_device
            )
            target_growth[rows, 0] = float(unit["growth"])
            delta_time[rows, 0] = float(unit["delta_time"])
            t1_stage_id[rows] = int(unit["t1_stage_id"])
            t2_stage_id[rows] = int(unit["t2_stage_id"])
            unit_level_id[rows] = int(unit["unit_level_id"])
            if self.source_context_mode == "cluster":
                cache_file = unit["source_cache_file"]
                edge_context = self._device_source_cell_context_index[
                    cache_file
                ].index_select(0, source_index_gpu)
                used_context, local_context = torch.unique(
                    edge_context, sorted=True, return_inverse=True
                )
                offset = sum(len(table) for table in context_tables)
                context_tables.append(
                    self._device_source_context_means[cache_file].index_select(
                        0, used_context
                    )
                )
                context_units.append(
                    torch.full(
                        (len(used_context),), batch_index,
                        dtype=torch.int64, device=target_device,
                    )
                )
                edge_context_index[rows] = local_context + offset

        result = {
            "zt": zt,
            "t": flow_time,
            "time_features": time_features,
            "target_ds": target_ds,
            "target_dq": target_dq,
            "target_growth": target_growth,
            "delta_time": delta_time,
            "t1_stage_id": t1_stage_id,
            "t2_stage_id": t2_stage_id,
            "unit_level_id": unit_level_id,
            "n_units": n_units,
            "pairs_per_unit": pairs_per_unit,
        }
        if self.source_context_mode == "unit":
            result["source_cluster_mean"] = self._device_source_gene_means.index_select(
                0, torch.as_tensor(
                    unit_indices, dtype=torch.int64, device=target_device
                )
            )
        else:
            result.update(
                {
                    "source_cluster_mean": torch.cat(context_tables, dim=0),
                    "source_context_index": edge_context_index,
                    "source_context_unit_index": torch.cat(context_units, dim=0),
                }
            )
        return result
