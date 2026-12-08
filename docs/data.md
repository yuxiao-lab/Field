# Data contract

Inputs are H5AD files, CSV/JSON manifests, NumPy arrays, and PyTorch checkpoints. Training requires the prepared resources below; an arbitrary H5AD alone is insufficient. The [tutorial](Tutorial/TUTORIAL.md) shows how the public APIs consume these resources.

## Sections and cell annotations

Cell and gene IDs must be unique, nonempty, and retain their order across H5AD files and caches. Numeric inputs must be finite.

| H5AD field | Requirement |
| --- | --- |
| `obs_names` | Cell identifiers used for exact membership mapping. |
| `var_names` | Gene identifiers appropriate for the species mapping resources. |
| `X` | Expression matrix used by QC for detection (`X > 0`). |
| `layers['count']` | Default raw-count input for encoding: nonnegative integer counts. Set `count_layer=None` only when raw counts are in `X`. |
| `obsm['spatial']` | One row per cell; the first two columns are XY. Encoding can use another explicit `spatial_key`; unit construction uses `spatial`. |
| `obs['final_cluster']` | Default cluster identity for training units; named clusters cannot contain semicolons. |
| `obs['single_unit_train_eligible']` | Nonmissing Boolean eligibility for single units. |
| `obs['manual_training_label']` | Eligible single cells must be `label1`. `label2` cells can participate in composite/whole units. |
| `obs['three_sample_filter_status']` | When present, eligible single/composite cells must have status `stable`. |
| `obs['final_label']` | When present, stable identities must agree with `final_cluster`; `other` is excluded from composite units. |

The three unit annotations are required by `build_training_units` with its default keys. Encoding and source-only prediction do not require paired labels. Whole units retain every cell in the supplied QC ROI, including `other` cells.

Assign each original section to exactly one of `train`, `val`, or `test` before unit construction. All derived units inherit the parent pair's split. Run `audit_slice_split_overlap` on both pair endpoints and resolve overlaps before fitting. Test sections do not enter transport or fitting; test-source QC and ROI selection are independent of the paired target.

## Whole-section coordinates

Keep the whole-section center `[x, y]` and positive RMS radius in a frame JSON with keys `center` and `rms`. Normalize every ROI/unit with that same frame; do not recompute the frame from an ROI. `prepare_flow_manifest(frame_policy="human_fixed_frames", frames_dir=...)` reads `<cache_stem>.json`. The `mouse_float32` policy computes its frame from the complete section cache before selecting unit members.

For ROI prediction, pass the recorded frame as `source_frame` and set `geometry_policy="source_frame_affine"`. Coordinates in the source H5AD and its encoder cache must agree exactly after conversion to float32.

## Encoder caches and normalization

`embed_source` writes an NPZ and a matching `.metadata.json` sidecar. Required cache arrays are `embedding` with shape `(n_cells, 512)`, `spatial` with shape `(n_cells, 2)`, and `obs_names` or `cell_id` with shape `(n_cells,)`. When both ID arrays exist, they must agree. Generated caches also contain token counts and encoding metadata; preserve these files together.

Flow preparation requires encoder provenance recording `embedding_dim=512`, `target_T2_used=false`, and a frozen encoder. Optional `eligible_train` and `eligible_val` arrays are Boolean vectors aligned to the full cache. Unit membership must satisfy any supplied split mask.

`normalization.npz` contains `q_mean`, `q_std` of shape `(512,)` and `spatial_mean`, `spatial_std` of shape `(2,)`, with positive standard deviations. Supply normalization metadata containing `fit_split="train"` and `frozen=true`. Fit these resources on training sections and reuse them for validation and prediction.

## Pair, section, and unit manifests

| Input to `prepare_flow_manifest` | Required columns |
| --- | --- |
| Pair CSV | `pair_id`, `source_sample`, `target_sample`, `split`, `T1_stage`, `T2_stage`. |
| Section CSV | Unique `sample_id`, `cache_file`; optional `encoder_metadata_file`. |
| Unit CSV | Unique `unit_id`, `pair_id`, `unit_level`, `n_T1`, `n_T2`, `membership_file`. |

Pair IDs must be unique; endpoints must be different sections. Membership NPZ files contain unique `source_obs_names` and `target_obs_names` that map to full-cache IDs; `n_T1` and `n_T2` must match their lengths. `build_training_units(...).write(...)` exports `all_units_unique_membership.csv` and its membership files. Retain its IDs and memberships rather than deriving them from transport samples.

Flow preparation produces `fm_input_manifest.csv`, `eligible_unit_manifest.csv`, normalization files, and paired transport NPZ/JSON files. The FM manifest adds `pair_file`, `source_cache_file`, `target_cache_file`, `T1_stage`, `T2_stage`, and positive `n_pairs`. Transport NPZ files contain matching integer `source_obs_index`/`target_obs_index` arrays in full-cache row order. Preserve their sidecars and referenced resources; training verifies input identities.

## Numerical transport exclusions

`prepare_flow_manifest` defaults to `numerical_failure_policy="skip"`: after bounded U-FGW retries, typed `NumericalConvergenceError` failures are excluded from OT supervision and recorded in `excluded_numerical_units.csv` and `.json`. Input validation, missing files, membership conflicts and programming errors still stop preparation. Use `numerical_failure_policy="raise"` for strict failure behavior.

`fm_input_manifest.csv` and `eligible_unit_manifest.csv` contain only accepted units; the full parent and original unit manifests remain available for audit. The report counts input, accepted and excluded units by split. All-filtered runs retain their audit with `status="no_usable_units"`; `training_ready` is false if no train units remain or an originally active train/validation split disappears. Check this flag before training.

These exclusions apply to OT supervision, not to cells in the source H5AD, overlapping units, decoder resources or frozen endpoint populations. Source membership, split assignments, scientific cost weights and convergence tolerances are unchanged.

## Prepared decoder and endpoint resources

The default decoder reader and CLI endpoint trainer expect an existing `prepared_root` with this layout. It is a data-preparation prerequisite, not an output of `prepare_flow_manifest` alone.

```text
prepared_root/
  PLAN.json
  sections.json
  resources/gene_panel.npy
  decoder/train_gene_statistics.npz
  data/cache/sections/<section>.npz
  data/cache/sections/<section>.counts.npz
  data/cache/eligibility/<source>__<target>.npz
  views/fm_input_manifest.csv
```

- `sections.json`: records with unique `section` and `split` (`train`, `val`, `test`).
- Section NPZ: `embedding` `(n, 512)`, `spatial` `(n, 2)`, unique `genes`, positive `library_size` `(n,)`, and Boolean `eligible_train`/`eligible_val` `(n,)`. The corresponding `.counts.npz` is a SciPy CSR raw-count matrix in the same cell/gene order.
- `PLAN.json`: `decoder_mmap_root` points to verified memory-mapped section arrays and CSR arrays. `field.training.cache_io.convert_mmap` converts existing section NPZ files using `kind="arrays"` and count NPZ files using `kind="csr"`; preserve the resulting `COMPLETE.json` files.
- `gene_panel.npy`: the ordered, unique decoder output genes. `train_gene_statistics.npz` contains matching `genes`, `mean`, and positive `std`, fitted on training expression. Means/std must remain finite and std positive in float16.
- The reader computes `log1p(counts * 10000 / library_size)` and tracks which panel genes each section measures. Preserve the original full-library sizes when supplying a subset of genes.
- Endpoint training additionally uses `training_pairs`, `validation_pairs`, and optional `test_pairs`/`heldout_pairs` in `PLAN.json`. IDs must be `<source>__<target>` and match section names.
- Endpoint eligibility NPZ files contain unique integer `source_obs_index` and `target_obs_index`, each selecting more than 15 cells within the corresponding split mask.
- `views/fm_input_manifest.csv` contains the FM fields plus `T1_h5ad` and `T2_h5ad`. Endpoint and FM parent pairs, splits, cache paths, and stages must agree. The endpoint trainer uses the same manifest and normalization as its parent FM checkpoint.

The Python decoder API also accepts explicit `train_split`/`val_split` objects; see its [validation contract](../src/field/training/decoder.py). The CLI uses the prepared layout above.

## Prediction and evaluation

A prediction configuration supplies `source_h5ad`, `source_cache`, `flow_checkpoint`, `decoder_checkpoint`, `normalization`, `output_path`, `pair_id`, chronological `conditioning_t1`/`conditioning_t2`, stage IDs, `scale_ratio`, and `scale_provenance`. The decoder checkpoint must contain its ordered genes and expression statistics, or these must be provided explicitly. See [PredictionConfig](../src/field/inference/predict.py) for optional fields.

Prediction H5AD files contain decoded `log1p(CP10K)` expression in `X`, the full decoder panel in `var_names`, XY in `obsm['spatial']`, predicted molecular states, parent-cell identities, growth values, and `uns['forecast_provenance']`.

Evaluation requires a frozen `EvaluationReference` and at least 16 prediction cells. The evaluator reads `X` directly without normalizing it: prepare observed reference expression as `log1p(CP10K)` from raw counts, in the same units as decoded predictions. Preserve the reference populations, gene panel, samples, anchors, and calibration bounds across models. CellNumber uses complete H5AD cell counts before metric sampling.
