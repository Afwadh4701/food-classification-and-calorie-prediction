# Food classification and calorie prediction

**Data Mining and Machine Learning · Group 6 · Heriot-Watt University Dubai · 2025**

A photo of a pizza can tell us what food is on the plate. Estimating its calories takes more information. We studied these as two separate tasks. Five classifiers recognise food in photographs, and five regressors estimate calories from the item's nutrition measurements and menu category.

[Try the models](#try-the-models) · [Download trained networks](https://github.com/Afwadh4701/food-classification-and-calorie-prediction/releases/tag/v1.0.0) · [Explore the notebooks](notebooks) · [Data sources](data/README.md) · [Team](#team)

## Try the models

Use Python 3.12 in a fresh virtual environment. Run the commands from the repository root.

```bash
git clone https://github.com/Afwadh4701/food-classification-and-calorie-prediction.git
cd food-classification-and-calorie-prediction
python -m venv .venv
```

Activate the environment with `source .venv/bin/activate` on macOS or Linux, or `.\.venv\Scripts\Activate.ps1` in Windows PowerShell.

### Estimate calories from a nutrition label

```bash
python -m pip install -r requirements.txt
python calories.py predict
```

The included [example CSV](data/example.csv) contains two held-out records. Random Forest estimates **933.83 kcal** for the vanilla cake and **606.59 kcal** for the Sicilian pizza. The recorded values are 1,000 and 610 kcal respectively.

Supply your own CSV with the same fields or choose a single model.

```bash
python calories.py predict --csv data/example.csv --model xgboost
```

### Classify a photograph

Replace `photo.jpg` with a local image. The default EfficientNetB0 model downloads once, verifies the file and prints the three highest-scoring categories. The photo stays on your computer.

```bash
python -m pip install -r requirements-vision.txt
python classify.py photo.jpg
python classify.py photo.jpg --model resnet50 --checkpoint best
```

For a lightweight baseline, `python classify.py photo.jpg --model naive-bayes` works with the base requirements alone. All ten model families are available for inference without retraining. See the [model guide](models/README.md) for filenames, standalone downloads and preprocessing.

## Calorie regression

![Feature importance for Decision Tree, Random Forest, Gradient Boosting and XGBoost](results/regression-feature-importance.jpg)

*Original figure from the Group 6 report, page 8. Total fat and calories from fat rank highest in the Random Forest model.*

[Explore the data](notebooks/01-nutrition.ipynb) · [Train and compare the models](notebooks/02-calorie-models.ipynb) · [Inspect individual predictions](results/test_predictions.csv)

The team table contains **455 menu items across seven restaurants**. The model uses 13 numeric measurements and 16 category indicators. Restaurant and item names are excluded. Each split has 318 training, 68 validation and 69 test records.

| Rebuilt model | Test R² | MAE (kcal) | RMSE (kcal) |
| --- | ---: | ---: | ---: |
| Random Forest | 0.9806 | 23.41 | 32.11 |
| XGBoost | 0.9688 | 22.48 | 40.66 |
| Gradient Boosting¹ | 0.9759 | 28.34 | 41.34 |
| Decision Tree | 0.8924 | 44.88 | 75.55 |
| K-nearest neighbours | 0.8753 | 60.64 | 81.36 |

¹ The [coursework splits](results/regression.csv) select the Gradient Boosting test set first. The other four models select the training set first. In a [second run with identical test rows](results/shared_split.csv), Gradient Boosting achieved **R² 0.9871** and **19.59 kcal MAE**, the lowest mean absolute error on that split.

Among the two models Afwadh implemented, XGBoost had a slightly smaller average absolute error. Random Forest had a lower RMSE, which gives larger errors more weight. Its largest miss was about 110 kcal on a 960 kcal item.

**Interpretation.** The inputs include calories from fat, a component of the target. One nutrition profile also appears on both sides of the common train/test split. These results measure how well the models can estimate energy from detailed menu labels. They do not establish performance on new restaurants or estimate portions from photographs.

## Image classification

The team evaluated 17 classes using 2,182 held-out images. Select a model to see its training plot, per-class scores and confusion matrix.

| Model notebook | Accuracy | Weighted F1 | Macro ROC AUC |
| --- | ---: | ---: | ---: |
| [EfficientNetB0](notebooks/03-efficientnetb0.ipynb) | **88.27%** | **0.8824** | **0.9925** |
| [ResNet50](notebooks/04-resnet50.ipynb) | 82.03% | 0.8197 | 0.9868 |
| [DenseNet121](notebooks/05-densenet121.ipynb) | 59.07% | 0.5845 | 0.9330 |
| [Traditional CNN](notebooks/06-cnn.ipynb) | 41.66% | 0.4068 | 0.8792 |
| [Gaussian Naive Bayes](notebooks/07-naive-bayes.ipynb) | 15.63% | 0.1365 | 0.6533 |

These [scores](results/image_metrics.csv) come from the original evaluation cells and team report. All eight neural checkpoints loaded successfully and produced 17-class predictions. We did not repeat the full neural training or evaluation. The original file order was unavailable. The rebuilt Gaussian Naive Bayes baseline achieved 16.13% on a deterministic split of the recovered images.

The [data notes](data/README.md) explain how to supply images for training, why repeated photographs can affect evaluation and how image classes differ from menu categories.

## Reproduce the analysis

```bash
python -m unittest -v
python calories.py train
python calories.py train --shared-split --output runs/common
```

The first training run reproduces the coursework split choices. The second uses identical rows across models. The commands save new models and metrics under `runs/`. To run the notebooks interactively, install JupyterLab in the same environment and run `jupyter lab`.

This edition consolidates the overlapping regression notebooks, replaces machine-specific paths, and preserves the team's original figures. The [repository models](models) include newly fitted calorie regressors and the Gaussian baseline. The [release](https://github.com/Afwadh4701/food-classification-and-calorie-prediction/releases/tag/v1.0.0) preserves the team's original Keras exports and checkpoints. Forks can use the same download links.

## Team

The team's contribution statement lists the following responsibilities.

| Contributor | Work |
| --- | --- |
| Afwadh Vezhapilly Basheer | Random Forest and XGBoost regression |
| Tanishq Shivram | Exploratory data analysis and traditional CNN |
| Ewin Varghese | EfficientNetB0, ResNet50, DenseNet121 and Naive Bayes |
| Rasal Benhar | Decision Tree and Gradient Boosting regression |
| Sahil Bodke | K-nearest neighbours regression |

The team credits [Fastfood Nutrition](https://www.kaggle.com/datasets/ulrikthygepedersen/fastfood-nutrition) by Ulrik Thyge Pedersen for the source nutrition data. See [data provenance](data/README.md) for transformations, attribution and both image sources.
