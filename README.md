# Food classification and calorie prediction

**[Read the case study](https://afwadh4701.github.io/#project/food-recognition)**

**Data Mining and Machine Learning · Group 6 · Heriot-Watt University Dubai · 2025**

We used nutrition labels to estimate the calories in fast-food items and photographs to identify 17 food categories. We evaluated five models for each task.

**I implemented the Random Forest and XGBoost regressors.** I used the calorie counts on the menu labels to measure prediction errors and looked at which nutrients mattered most to each model.

[Try the models](#try-the-models) · [Download trained networks](https://github.com/Afwadh4701/food-classification-and-calorie-prediction/releases/tag/v1.0.0) · [Explore the notebooks](notebooks) · [Data sources](data/README.md) · [Team](#team)

## Calorie regression

![Feature importance for Decision Tree, Random Forest, Gradient Boosting and XGBoost](results/regression-feature-importance.jpg)

*From page 8 of our project report. In my Random Forest model, total fat and calories from fat were the two most important features.*

[Explore the data](notebooks/01-nutrition.ipynb) · [Train and compare the models](notebooks/02-calorie-models.ipynb) · [Inspect individual predictions](results/test_predictions.csv)

We used **455 menu items from seven restaurants**. We kept 13 nutrition measurements, encoded 16 food categories and excluded restaurant and item names. Each model used 318 items for training, 68 for validation and 69 for testing.

The table shows the results of refitting our models with the [coursework splits](results/regression.csv).

| Model | Test R² | MAE (kcal) | RMSE (kcal) |
| --- | ---: | ---: | ---: |
| Random Forest | 0.9806 | 23.41 | 32.11 |
| XGBoost | 0.9688 | 22.48 | 40.66 |
| Gradient Boosting | 0.9759 | 28.34 | 41.34 |
| Decision Tree | 0.8924 | 44.88 | 75.55 |
| K-nearest neighbours | 0.8753 | 60.64 | 81.36 |

### What I found

I got a mean absolute error of **22.48 kcal with XGBoost** and **23.41 kcal with Random Forest**. The difference was less than one calorie per item. When I gave larger mistakes more weight by looking at RMSE, Random Forest came out ahead at 32.11 kcal compared with 40.66 kcal for XGBoost.

In our original experiments, we selected the test set first for Gradient Boosting and the training set first for the other models. That meant Gradient Boosting saw different test items. In a [follow-up comparison using the same 69 items](results/shared_split.csv), Gradient Boosting had the lowest mean absolute error at **19.59 kcal**.

I interpret the high R² scores with some caution because calories from fat already account for part of the total we wanted to predict. We also had one nutrition profile in both the training and test sets. We didn’t test how well these models generalise to a new restaurant.

## Check my predictions

I used the same 69 test items for Random Forest and XGBoost. To inspect a specific miss, filter [the predictions](results/test_predictions.csv) by model and match the row number across the two sets. The absolute difference between the predicted and labelled calories gives the error in kcal for that item.

The [regression table](results/regression.csv) separates training, validation and test scores. The [image results](results/image_metrics.csv) use a separate set of photographs. Our image classifiers predict food categories. They cannot estimate the energy in a photographed portion.

## Image classification

We tested our classifiers on **2,182 images across 17 food categories**. EfficientNetB0 achieved our highest accuracy at **88.27%**. Each notebook includes the original training figure, per-class results and confusion matrix.

| Model notebook | Accuracy | Weighted F1 | Macro ROC AUC |
| --- | ---: | ---: | ---: |
| [EfficientNetB0](notebooks/03-efficientnetb0.ipynb) | **88.27%** | **0.8824** | **0.9925** |
| [ResNet50](notebooks/04-resnet50.ipynb) | 82.03% | 0.8197 | 0.9868 |
| [DenseNet121](notebooks/05-densenet121.ipynb) | 59.07% | 0.5845 | 0.9330 |
| [Traditional CNN](notebooks/06-cnn.ipynb) | 41.66% | 0.4068 | 0.8792 |
| [Gaussian Naive Bayes](notebooks/07-naive-bayes.ipynb) | 15.63% | 0.1365 | 0.6533 |

We recorded these [scores](results/image_metrics.csv) in our original notebooks and report. All eight saved neural networks passed a prediction check for this release. The full neural training and evaluation were not repeated. Our original file order was unavailable, so the rebuilt Gaussian Naive Bayes baseline used a different, reproducible split and reached 16.13% accuracy.

The [data notes](data/README.md) explain how to supply images for training, why repeated photographs can affect evaluation and how image classes differ from menu categories.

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

## Reproduce the analysis

```bash
python -m unittest -v
python calories.py train
python calories.py train --shared-split --output runs/common
```

The first training run reproduces the coursework split choices. The second uses identical rows across models. The commands save new models and metrics under `runs/`. To run the notebooks interactively, install JupyterLab in the same environment and run `jupyter lab`.

The [models folder](models) contains the refitted calorie regressors and Gaussian baseline. Our [original Keras exports and checkpoints](https://github.com/Afwadh4701/food-classification-and-calorie-prediction/releases/tag/v1.0.0) are available separately, so you can download just the network you need.

## Team

Here’s how we divided the work.

| Contributor | Work |
| --- | --- |
| Afwadh Vezhapilly Basheer | Random Forest and XGBoost regression |
| Tanishq Shivram | Exploratory data analysis and traditional CNN |
| Ewin Varghese | EfficientNetB0, ResNet50, DenseNet121 and Naive Bayes |
| Rasal Benhar | Decision Tree and Gradient Boosting regression |
| Sahil Bodke | K-nearest neighbours regression |

We used [Fastfood Nutrition](https://www.kaggle.com/datasets/ulrikthygepedersen/fastfood-nutrition) by Ulrik Thyge Pedersen as our nutrition data source. See [data provenance](data/README.md) for transformations, attribution and both image sources.
