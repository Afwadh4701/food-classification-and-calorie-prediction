# Data and provenance

## Nutrition

We used [Fastfood Nutrition by Ulrik Thyge Pedersen](https://www.kaggle.com/datasets/ulrikthygepedersen/fastfood-nutrition) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). We assigned menu categories and prepared a separate one-hot encoded table for regression. The processed records here may differ from the upstream download.

| File | Contents |
| --- | --- |
| [nutrition.csv](nutrition.csv) | 455 rows, 7 restaurants, 16 menu categories and 17 columns including calories |
| [encoded.csv](encoded.csv) | The same 455 records with 16 binary category columns replacing the category label |
| [example.csv](example.csv) | Two held-out records without the target, with item-name whitespace trimmed |

The input comprises 13 numeric fields and a category. Use the exact spelling in the nutrition table. Fat, carbohydrate, sugar, fibre and protein fields are measured in grams, cholesterol and sodium in milligrams, and calories and calories from fat in kcal. Keep vitamins and calcium on the source table's scale. Restaurant, item name and total calories do not enter the model.

Our original exploratory notebook reads `fastfood.csv`. That raw file is absent from the project archive, so the original cleaning and category assignments cannot be reproduced exactly. The processed table has no missing values. It retains the original item names, including spelling and encoding inconsistencies. We used these records for coursework.

## Images

We combined [Food Classification](https://www.kaggle.com/datasets/rahulbajaj046/food-classification) with [Fast Food Classification Dataset](https://www.kaggle.com/datasets/utkarshsaxenadn/fast-food-classification-dataset). The class mapping and counts in [image_classes.json](image_classes.json) describe our collection. Downloading the two source datasets alone will not reproduce our exact selection. Check the respective source terms before using or sharing photographs.

- **Prediction** only requires one local image and a trained model.
- **Training the four neural networks** requires one folder per class directly under `data/images/`, for example `data/images/Burger/example.jpg`. Alternatively, set `FOOD_IMAGE_DIR` to the folder containing all 17 class directories before launching Jupyter.
- **Training Gaussian Naive Bayes** supports the same folder layout in its notebook. The command `python image_data.py path/to/images.zip` reads a ZIP with one folder per class and writes `runs/gaussian-nb.npz`. Try this output with `python classify.py photo.jpg --model naive-bayes --model-dir runs`.

Use the 17 exact class names listed in the JSON file. The order is case-sensitive, sorted by class name. Image labels and nutrition categories are separate. For example, the image dataset includes Crispy Chicken as its own class.

## What the archive contains

Of 14,545 image files, 14,541 passed the original extension filter and the image integrity check. The remaining four are AVIF. The eligible set has 14,426 distinct file hashes. Two files by content occur under more than one label. Repeated content may cross splits and inflate accuracy.

The training notebooks sort by class and filename before a stratified 70/15/15 split with seed 42. In the full collection this gives 10,178 training, 2,181 validation and 2,182 test images. Our archive does not contain the original file order or the exact split lists. The reproduced split is stable, but cannot be treated as the original test set.

For a new benchmark, resolve conflicting labels, group identical images before splitting and hold out the same groups across architectures. The published historical results predate those controls.
