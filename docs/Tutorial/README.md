# Tutorials

Choose a tutorial and run the code in order.

| Tutorial | Topics |
|---|---|
| [Predicting mouse embryo development from a single spatial snapshot](TUTORIAL.md) | Prediction and downstream analysis from E11.5 to E12.5. |
| [Modelling liver development: a complete workflow](LIVER_QUICKSTART.md) | Preprocessing, training and prediction from raw sections. |
| [Preprocessing and augmentation](HUMAN_EMBRYO_PREPROCESSING.md) | Data splits, ICPC and training units. |
| [Encoding](HUMAN_EMBRYO_ENCODING.md) | Molecular embeddings and cell indices. |
| [U-FGW transport](HUMAN_EMBRYO_TRANSPORT.md) | Correspondences based on expression, position and internal geometry. |
| [Model training](HUMAN_EMBRYO_TRAINING.md) | Flow matching and endpoint expression fine-tuning. |
| [Independent prediction](HUMAN_EMBRYO_PREDICTION.md) | Single-section input, integration and cell resampling. |
| [Evaluation](HUMAN_EMBRYO_EVALUATION.md) | Nine metrics and the overall score. |

The repository includes rendered pages, notebooks and compact source data for the visual walkthroughs. Users download public raw data separately, and pretrained models and encoder resources are installed under `resources/`. Human intermediate outputs are not distributed. The six Human modules generate their intermediates from public sections and the versioned input tables. Recorded cluster decisions are matched by stable cell membership, with new review required for unmatched clusters. Saved figures show the completed reference experiment, not an execution of the revised workflow. New runs write to the ignored `outputs/` and `visual_outputs/` directories.

The mouse and liver notebooks display recorded results from completed runs. Their `examples/*/publication/` receipts identify the original executed notebooks by SHA-256 and preserve execution counts, phases, code hashes and the exact existing display outputs. Publication snapshots contain compact display views, not the full original execution logs. The original raw execution archives are retained separately. Rebuilding the documentation does not run models.

From the repository root, install the documentation dependencies and rebuild:

```bash
python -m pip install -e '.[docs]'
python docs/Tutorial/tools/sync_tutorial.py
python docs/Tutorial/tools/check_tutorial.py
```

The build verifies snapshot hashes and exact code correspondence before restoring outputs, then checks local page links. Changes to executed code require a new verified execution or removal of the affected publication snapshot; editing its checksum alone does not establish that new code was executed.

Provenance tables use `archived-input://` or `archived-source://` identifiers for historical sources that are not distributed with this repository. These identifiers are descriptive records, not download URLs or runtime paths. Plotting scripts use the bundled numeric summaries; reconstructing summaries from raw archived runs requires those original inputs.
