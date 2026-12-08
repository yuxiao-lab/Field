# Tutorial resources

Download raw public datasets independently from their original providers. Field does not redistribute these raw sections. Pretrained models and encoder resources are distributed separately from the source code. Human intermediate outputs are not distributed. Keep the bundle directory beside the checkout:

```text
release/
├── Field/
└── bundles/
    ├── mouse_model/
    └── encoder/
```

From the `Field` directory, install the resources for a tutorial:

```bash
python tools/install_tutorial_resources.py --bundle-root ../bundles --profile mouse
```

Replace `mouse` with `liver` or `human`, or use `all`. Add `--link` to use relative symbolic links to the bundles instead of copying their files. Keep linked bundles alongside the checkout.

| Profile | Resource bundles |
| --- | --- |
| `mouse` | Mouse models and encoder resources |
| `liver` | Mouse models and encoder resources |
| `human` | Encoder resources, plus mouse models for optional transfer initialization |

The installer skips raw public-data bundles. It validates checksums and retains any existing files with different contents. Bundle versions and file checksums are recorded in [catalog.json](catalog.json). Public download URLs have not yet been assigned to this staged release.

## Download public input data

Place the downloaded sections directly in these locations within the checkout:

```text
resources/data/mouse/E11.5_E1S4.MOSTA.h5ad
resources/data/mouse/E12.5_E1S2.MOSTA.h5ad
resources/data/human_embryo/<sample_id>.h5ad
```

The E12.5 mouse section is the observed reference for comparison and evaluation. Select human sections using the pair definitions in `resources/liver/input_pairs.csv` and `resources/human_embryo/pair_manifest.csv`. The catalog records the filenames and checksums of the reference copies; entries marked `user-supplied-public-data` are excluded from resource installation and upload. A downloaded file must follow the [data contract](../docs/data.md), including the identifiers, expression layers and coordinates used by the tutorial; renaming an incompatible file is insufficient.

## Paths used by the tutorials

| Path | Contents |
| --- | --- |
| `data/mouse/` | Original E11.5 E1S4 and E12.5 E1S2 sections |
| `data/human_embryo/` | Original human embryo sections, shared with the liver tutorial |
| `model/` | Pretrained mouse flow, decoder and fixed normalization; stage conditions and training-set scale lookup |
| `annotation/mouse_train16/` | Frozen mouse tissue classifier and transforms |
| `nicheformer/`, `encoder/` | Molecular encoder and gene mappings |
| `human_embryo/`, `liver/` | Small input-pair definitions, stage settings, ROI/ICPC and orientation configuration, included in Git |

Run tutorial code from `docs/Tutorial`. It reads `../../resources` and creates new intermediates, predictions and evaluation results under `outputs/`.

The mouse, liver and human tutorials start from original sections. Human preprocessing uses the versioned pair manifest, orientation settings and recorded cluster decisions in `human_embryo/`. The tutorial regenerates embeddings, normalization, expression statistics, OT and evaluation references; it does not read a historical reference run. Recorded decisions are applied only to matching stable cell memberships. Inspect and label any unmatched clusters before continuing. Full GPU execution of the revised Human workflow is pending; the shipped figures remain the completed reference results.

Human input labels are `obs['celltype']` with `layers['counts']`. Mouse labels are `obs['annotation']` with `layers['count']`. Both use `obsm['spatial']`.

Human tutorial figures, score tables and compact plotting arrays remain in `docs/Tutorial/examples/human_embryo/` and do not require the historical run for viewing. Small settings are versioned in this repository. Numerical model resources remain bundled together with their matching weights. Nicheformer files retain their supplied license and documentation.

The fixed liver example includes approved `resources/liver/label_decisions.csv` decisions and a matching fingerprint manifest. The tutorial applies this table directly when its pair and cluster fingerprints match the generated ICPC review packets. New data or changed clusters require new model-assisted or manual review decisions.

Human `label_decisions.csv` records the model visual review actually used in the completed experiment, including five standalone-single exclusions; it does not represent individual human confirmation of each cluster. `label_decisions.provenance.json` records its source checksums.
