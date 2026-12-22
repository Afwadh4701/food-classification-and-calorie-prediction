# Saved models

The [v1.0.0 release](https://github.com/Afwadh4701/food-classification-and-calorie-prediction/releases/tag/v1.0.0) contains all eight Keras files. [classify.py](../classify.py) downloads one selected file, checks its SHA-256 and caches it here. You can also place a downloaded file here manually without changing its name.

| Option | Final export | Best validation checkpoint |
| --- | --- | --- |
| `efficientnetb0` | [FINAL-EFFICIENTNETB0.keras](https://github.com/Afwadh4701/food-classification-and-calorie-prediction/releases/download/v1.0.0/FINAL-EFFICIENTNETB0.keras) | [EfficientNetB0-BestModel.keras](https://github.com/Afwadh4701/food-classification-and-calorie-prediction/releases/download/v1.0.0/EfficientNetB0-BestModel.keras) |
| `resnet50` | [FINAL-RESNET50.keras](https://github.com/Afwadh4701/food-classification-and-calorie-prediction/releases/download/v1.0.0/FINAL-RESNET50.keras) | [ResNet50-BestModel.keras](https://github.com/Afwadh4701/food-classification-and-calorie-prediction/releases/download/v1.0.0/ResNet50-BestModel.keras) |
| `densenet121` | [FINAL-DENSENET121.keras](https://github.com/Afwadh4701/food-classification-and-calorie-prediction/releases/download/v1.0.0/FINAL-DENSENET121.keras) | [Densenet121-BestModel.keras](https://github.com/Afwadh4701/food-classification-and-calorie-prediction/releases/download/v1.0.0/Densenet121-BestModel.keras) |
| `cnn` | [FINAL-TRADITIONALCNN.keras](https://github.com/Afwadh4701/food-classification-and-calorie-prediction/releases/download/v1.0.0/FINAL-TRADITIONALCNN.keras) | [TraditionalCNN-BestModel.keras](https://github.com/Afwadh4701/food-classification-and-calorie-prediction/releases/download/v1.0.0/TraditionalCNN-BestModel.keras) |

The two ResNet exports have different model weights. The other three pairs contain identical inference weights, although the file hashes differ. `best` identifies a checkpoint saved by the original training callback. A checkpoint label alone does not establish its accuracy on future data.

All neural models take 256 × 256 RGB images, resized with nearest-neighbour interpolation. The CLI preserves the original input pipeline. EfficientNetB0 uses 0–255 pixels, the traditional CNN divides by 255, and the ResNet and DenseNet pipelines apply the application preprocessing at the generator and inside the saved graph. Changing the preprocessing changes the prediction.

## Rebuilt artifacts in this directory

- The four scikit-learn regressors are compressed Joblib files. Load them only from a trusted copy of this project. Pickle-based files can execute code when loaded.
- XGBoost stores its trees in `xgboost.json`. The training sample means and scales are in `scaler.json` and the exact input order is in `features.json`.
- `gaussian-nb.npz` contains per-class means, variances, priors and labels for flattened 32 × 32 RGB images. Its loader uses NumPy with pickle disabled.

Our original project included training code for these six models. This folder contains fresh fits of those models so you can run predictions immediately. See [checksums.json](checksums.json) for bundled files and [vision.json](vision.json) for the eight release assets. Retraining writes to `runs/` by default and leaves these reference models in place.
