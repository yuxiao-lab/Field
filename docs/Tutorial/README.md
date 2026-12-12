# Tutorials

Browse the code and figures below. To run the examples, [download Field with the matching notebooks](https://github.com/yuxiao-lab/Field/archive/c03d8c03c6c25ab5d70fe18e42194719c97aaf67.zip) and follow the [installation guide](INSTALL.md).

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

These pages are static. The [full tutorial source](https://github.com/yuxiao-lab/Field/tree/c03d8c03c6c25ab5d70fe18e42194719c97aaf67/docs/Tutorial) includes the notebooks, helper scripts, plotting data and records for the displayed results. The figures show completed reference runs. Download public input data and [model resources](https://github.com/yuxiao-lab/Field/blob/c03d8c03c6c25ab5d70fe18e42194719c97aaf67/resources/README.md) separately.

To check local links, assets and Python syntax in the static site, run `python tools/check_static_tutorial.py` from the current repository root.
