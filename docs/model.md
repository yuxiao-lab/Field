# Model

Field represents each cell by a molecular state **Q ∈ ℝ⁵¹²** and a spatial state **S ∈ ℝ²**. A frozen Nicheformer encoder produces Q; training-fitted means and standard deviations standardize its dimensions. S uses the section's recorded center and RMS radius. An ROI retains the whole-section frame.

## Transport supervision

Training pairs connect two measured stages. Exact cell memberships define single, composite/grid, and whole units. Whole units contain all retained cells in the supplied QC ROI; single units contain stable, eligible `label1` cells; stable `label2` cells can enter composite units.

- **UFGW:** non-whole units use unbalanced fused Gromov–Wasserstein transport with molecular cost, direct XY cost, and spatial structure cost.
- **Sparse UOT:** whole units use sparse unbalanced optimal transport with molecular and spatial costs.

The default dispatch samples 32,768 pairs per unit. Transport records include sampled full-section row indices, transported masses, solver settings, and input identities. Only training and validation units enter transport supervision.

## Three flow fields

`SharedStageFlowModel` predicts molecular velocity `dq_dt`, spatial velocity `ds_dt`, and log-population growth rate `dlogw_dt`. The fields share stage embeddings and receive time conditioning. The molecular branch also receives source-only spatial kNN molecular context (32 neighbors by default). Spatial and growth branches have separate trunks in the default training configuration.

Flow matching interpolates transport-matched endpoints and learns their displacement over the stage interval. Default objectives combine spatial velocity error, molecular displacement error, unit-level molecular mean error, and growth-rate error. The growth target is based on `log((n_T2 + 1) / (n_T1 + 1))`.

## Decoder and endpoint fine-tuning

The residual decoder maps unstandardized Q to standardized expression over a fixed gene panel. Its output combines a linear path with a residual nonlinear path. `DecoderTrainingConfig` defaults to width 4,608, expansion 9,216, and four residual blocks. Training expression is `log1p(CP10K)`; section-specific gene masks identify measured genes.

`endpoint_finetuning` uses the trained decoder and endpoint expression to refine the molecular branch and source-context encoder. Shared stage embeddings, the spatial branch, the growth branch, and decoder weights remain frozen. The objective includes mean expression, differential expression, distribution, spatial-expression, and neighborhood terms alongside auxiliary flow supervision.

## Prediction

Prediction uses one independently prepared source section. It integrates the full state, molecular state, and growth weights with Euler steps (200 by default), then resamples the population from the growth weights. The same parent indices select molecular states and coordinates. The decoder restores expression using its training mean/std and clips negative expression to zero.

Stage IDs and chronological conditioning times must match the checkpoint. `reverse=True` changes the integration direction. Geometry uses an explicit positive scale ratio and its training provenance. For an ROI, provide its whole-section `source_frame` and use `geometry_policy="source_frame_affine"` to preserve the ROI's offset. Optional spatial calibration is enabled by default.

A `FieldModel` bundle contains flow and decoder checkpoints with checksums. Source data, encoder resources, normalization, and scale inputs are supplied separately.

## Nine-metric evaluation

Evaluation uses fixed truth gene panels, samples, anchors, and calibration bounds. References are not fitted on model predictions.

| Group | Metrics | Total weight |
| --- | --- | --- |
| Expression | DES, DCS, MMDS, CSS | 0.4 |
| Spatial | SDDS, ODS, TSRS, NFS | 0.4 |
| Population | CNS (`CellNumber`) | 0.2 |

Each expression/spatial metric contributes weight 0.1. MMDS scores expression-distribution agreement using MMD. SDDS maps the pairwise-distance discrepancy W₁ to `2**(-W₁ / 0.05)`. ODS uses squared occupancy Dice, and TSRS compares RMS radii as `exp(-abs(log(R_prediction / R_target)))`. CNS is the smaller complete cell count divided by the larger count (`CellNumber` in the protocol; `cell_number_skill` in the returned result). DES, DCS, MMDS, CSS, and NFS use frozen calibration bounds.

The evaluator returns a 0–100 total for each pair; multi-pair summaries average pair totals equally. See [the scoring implementation](../src/field/evaluation/scoring.py) and [data requirements](data.md).
