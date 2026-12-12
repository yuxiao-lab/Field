# Developmental visualization

`field.visualization` accepts saved spatial states and summary tables; plotting does not run or modify the model.

| Function | Input | Output |
|---|---|---|
| `plot_spatial_velocity` | Spatial frames, tracked-region bounds and stored velocity grid | Observations, predicted spatial velocity and zooms |
| `plot_cell_trajectories` | Spatial frames and matching source-parent coordinates | Oblique space–time planes and tracked-region zooms |
| `plot_cell_number_trajectories` | `age`, `role`, `tissue`, `count`; annotation palette | Observed and predicted tissue counts |
| `plot_state_transitions` | Node counts and source-parent transition counts | Annotation-state alluvial plots |
| `plot_gene_expression_trajectories` | `scope`, `gene`, `role`, `age`, `mean_log1p_cp10k` | Expression trajectories |

All functions return the saved path, accept `output_path` and `dpi`, preserve editable SVG text, and refuse existing outputs. Roles are `observed_source`, `predicted` and `observed_target`.

Spatial frames contain `age`, `role`, an N×2 `xy` array, `labels`, and optional annotation `confidence`. Trajectory data contain `ages`, `xy_fixed`, `labels`, `origin`, `roi_bounds`, `roi_ids` and `zoom_line_ids`; indices identify common source parents. Velocity grids contain `age`, `panel` (`whole`/`zoom`), `x`, `y`, `vx_per_day`, `vy_per_day` and `n_source_states` in the same coordinate frame.

State nodes contain `origin`, `age`, `tissue`, `n`, `cohort_n`; edges contain `origin`, `age_from`, `age_to`, `type_from`, `type_to`, `n`. Edge marginals must match node counts. Annotation flows and source-parent links are model summaries, not measured lineage.

[Mouse embryo tutorial](Tutorial/TUTORIAL.md) · [Runnable notebook](https://github.com/yuxiao-lab/Field/blob/c03d8c03c6c25ab5d70fe18e42194719c97aaf67/docs/Tutorial/Field_tutorial.ipynb)

Use `show_notes=False, show_panel_labels=False` for uncluttered display exports. `groups=[['Dermomyotome']]` selects its count curve; `origins=['Dermomyotome']` selects its source-parent cohort. Original defaults are preserved.
