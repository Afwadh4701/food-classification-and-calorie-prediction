# Data and provenance

## Nutrition

Group 6 credits [Fastfood Nutrition by Ulrik Thyge Pedersen](https://www.kaggle.com/datasets/ulrikthygepedersen/fastfood-nutrition) as the source. See [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). These are the course team's processed records, with food categories and a separate one-hot transformation. The team files may differ from records in the upstream download.

| File | Contents |
| --- | --- |
| [nutrition.csv](nutrition.csv) | 455 rows, 7 restaurants, 16 menu categories and 17 columns including calories |
| [encoded.csv](encoded.csv) | The same 455 records with 16 binary category columns replacing the category label |
| [example.csv](example.csv) | Two held-out records without the target, with item-name whitespace trimmed |

The input comprises 13 numeric fields and a category. Use the exact spelling in the nutrition table. Fat, carbohydrate, sugar, fibre and protein fields are measured in grams, cholesterol and sodium in milligrams, and calories and calories from fat in kcal. Keep vitamins and calcium on the source table's scale. Restaurant, item name and total calories do not enter the model.

The original raw `fastfood.csv` used for exploratory work was absent. The processed file has no nulls. The original category assignment and missing-value decisions cannot be reconstructed exactly. Item names and values are retained as supplied, including spelling and encoding inconsistencies. These are coursework records, unsuitable for dietary decisions.

## Images

The team combined [Food Classification](https://www.kaggle.com/datasets/rahulbajaj046/food-classification) with [Fast Food Classification Dataset](https://www.kaggle.com/datasets/utkarshsaxenadn/fast-food-classification-dataset). The class mapping and counts in [image_classes.json](image_classes.json) reflect the team's collection. Downloading the two source datasets alone will not reconstruct the team's curated selection. Check the respective source terms before using or sharing photographs.

- **Prediction** only requires one local image and a trained model.
- **Training the four neural networks** requires one folder per class directly under `data/images/`, for example `data/images/Burger/example.jpg`. Alternatively, set `FOOD_IMAGE_DIR` to the folder containing all 17 class directories before launching Jupyter.
- **Training Gaussian Naive Bayes** supports the same folder layout in its notebook. The command `python image_data.py path/to/images.zip` reads a ZIP with one folder per class and writes `runs/gaussian-nb.npz`. Try this output with `python classify.py photo.jpg --model naive-bayes --model-dir runs`.

Use the 17 exact class names listed in the JSON file. The order is case-sensitive, sorted by class name. Image labels and nutrition categories are separate. For example, the image dataset includes Crispy Chicken as its own class.

## What the archive contains

Of 14,545 image files, 14,541 passed the original extension filter and the image integrity check. The remaining four are AVIF. The eligible set has 14,426 distinct file hashes. Two files by content occur under more than one label. Repeated content may cross splits and inflate accuracy.

The training notebooks sort by class and filename before a stratified 70/15/15 split with seed 42. In the full collection this gives 10,178 training, 2,181 validation and 2,182 test images. The original filesystem order and exact file lists were not saved. The reproduced split is stable, but cannot be treated as the original test set.

For a new benchmark, resolve conflicting labels, group identical images before splitting and hold out the same groups across architectures. The published historical results predate those controls.
