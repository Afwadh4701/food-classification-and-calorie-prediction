"""Rebuild or use the five tabular regressors from the Group 6 project."""

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

ROOT = Path(__file__).resolve().parent
MODELS = ("random-forest", "xgboost", "gradient-boosting", "decision-tree", "knn")
SEED = 42
TARGET = "calories"


def dataset():
    """Verify that the one-hot table is exactly the transformation of nutrition.csv."""
    raw = pd.read_csv(ROOT / "data/nutrition.csv")
    encoded = pd.read_csv(ROOT / "data/encoded.csv")
    pd.testing.assert_frame_equal(
        pd.get_dummies(raw, columns=["category"], dtype=int), encoded
    )
    if raw.isna().any().any() or raw.duplicated().any():
        raise ValueError("Review incomplete or duplicate records before training.")
    return encoded.drop(columns=["restaurant", "item", TARGET]), raw[TARGET], raw


def split_rows(n, original_gradient=False):
    rows = np.arange(n)
    if original_gradient:
        pool, test = train_test_split(rows, test_size=0.15, random_state=SEED)
        train, valid = train_test_split(pool, test_size=0.176, random_state=SEED)
    else:
        train, pool = train_test_split(rows, test_size=0.30, random_state=SEED)
        valid, test = train_test_split(pool, test_size=0.50, random_state=SEED)
    return {"train": train, "validation": valid, "test": test}


def fit_forest(X, y, rows):
    """Compare all four coursework settings by validation R² only."""
    candidates = []
    best_score, best = -np.inf, None
    for trees, depth in [(50, 3), (100, 5), (150, 7), (200, 10)]:
        model = RandomForestRegressor(
            n_estimators=trees, max_depth=depth, random_state=SEED
        )
        model.fit(X.iloc[rows["train"]], y.iloc[rows["train"]])
        v = rows["validation"]
        score = model.score(X.iloc[v], y.iloc[v])
        candidates.append({"trees": trees, "max_depth": depth, "validation_r2": score})
        if score > best_score:
            best_score, best = score, model
    return best, pd.DataFrame(candidates)


def fit_xgb(X, y):
    """Resume for one round at a time as in the notebook, preserving its RNG behaviour."""
    scaler = StandardScaler().fit(X)
    scaled = scaler.transform(X)
    train = xgb.DMatrix(scaled, label=y.to_numpy(), nthread=1)
    params = {
        "objective": "reg:squarederror",
        "eta": 0.1,
        "max_depth": 6,
        "min_child_weight": 3,
        "gamma": 0.1,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_lambda": 1,
        "reg_alpha": 0.1,
        "eval_metric": "rmse",
        "random_state": SEED,
        "nthread": 1,
    }
    booster = None
    for _ in range(100):
        booster = xgb.train(
            params, train, num_boost_round=1, xgb_model=booster, verbose_eval=False
        )
    return booster, {"mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist()}


def predict(model, X):
    if isinstance(model, tuple):
        booster, scaler = model
        transformed = (X.to_numpy() - np.array(scaler["mean"])) / np.array(
            scaler["scale"]
        )
        return booster.predict(xgb.DMatrix(transformed, nthread=1))
    return model.predict(X)


def score(y, p):
    return {
        "r2": r2_score(y, p),
        "mae": mean_absolute_error(y, p),
        "rmse": mean_squared_error(y, p) ** 0.5,
        "mse": mean_squared_error(y, p),
    }


def train(output, shared=False):
    X, y, _ = dataset()
    models = output / "models"
    results = output / "results"
    for folder in (models, results):
        folder.mkdir(exist_ok=True, parents=True)
    (models / "features.json").write_text(json.dumps(list(X.columns), indent=2) + "\n")
    config = {
        "knn": KNeighborsRegressor(n_neighbors=5, weights="uniform"),
        "decision-tree": DecisionTreeRegressor(
            max_depth=7, min_samples_split=10, min_samples_leaf=5, random_state=SEED
        ),
        "gradient-boosting": GradientBoostingRegressor(
            n_estimators=80,
            max_depth=4,
            learning_rate=0.1,
            min_samples_split=10,
            random_state=SEED,
        ),
    }
    metrics, predictions, imports = [], [], []
    for key in MODELS:
        legacy = key == "gradient-boosting" and not shared
        rows = split_rows(len(X), legacy)
        tr = rows["train"]
        if key == "random-forest":
            model, candidates = fit_forest(X, y, rows)
            candidates.to_csv(results / "forest_selection.csv", index=False)
        elif key == "xgboost":
            model = fit_xgb(X.iloc[tr], y.iloc[tr])
        else:
            model = config[key].fit(X.iloc[tr], y.iloc[tr])
        if key == "xgboost":
            model[0].save_model(models / "xgboost.json")
            (models / "scaler.json").write_text(json.dumps(model[1], indent=2) + "\n")
        else:
            joblib.dump(model, models / f"{key}.joblib", compress=4)
        for part, idx in rows.items():
            pred = predict(model, X.iloc[idx])
            metrics.append(
                dict(
                    model=key,
                    split=part,
                    rows=len(idx),
                    partition="test-first" if legacy else "train-first",
                    **score(y.iloc[idx], pred),
                )
            )
            if part == "test":
                predictions.extend(
                    {
                        "model": key,
                        "row": int(r),
                        "actual": int(y.iloc[r]),
                        "predicted": float(v),
                    }
                    for r, v in zip(idx, pred)
                )
        if key == "random-forest":
            val = rows["validation"]
            imp = permutation_importance(
                model, X.iloc[val], y.iloc[val], n_repeats=8, random_state=SEED
            )
            imports = pd.DataFrame(
                {
                    "feature": X.columns,
                    "r2_drop": imp.importances_mean,
                    "std": imp.importances_std,
                }
            ).sort_values("r2_drop", ascending=False)
    metrics = pd.DataFrame(metrics)
    metrics.to_csv(results / "regression.csv", index=False, float_format="%.8f")
    pd.DataFrame(predictions).to_csv(
        results / "test_predictions.csv", index=False, float_format="%.8f"
    )
    imports.to_csv(results / "forest_importance.csv", index=False, float_format="%.8f")
    print(metrics.query('split == "test"').round(4).to_string(index=False))
    return metrics


def load_bundled(key):
    """Load only the repository's checksum-verified artifacts. Never load unknown pickles."""
    if key not in MODELS:
        raise ValueError(f"Unknown regressor {key}")
    root = ROOT / "models"
    if key == "xgboost":
        booster = xgb.Booster(params={"nthread": 1})
        booster.load_model(root / "xgboost.json")
        return booster, json.loads((root / "scaler.json").read_text())
    path = root / f"{key}.joblib"
    expected = json.loads((root / "checksums.json").read_text())[path.name]
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Unexpected checkpoint contents in {path.name}.")
    return joblib.load(path)


def encode_input(table):
    """Validate and align a new nutrition record. Missing measurements are never set to zero."""
    expected = json.loads((ROOT / "models/features.json").read_text())
    nutrients = [k for k in expected if not k.startswith("category_")]
    categories = {
        k.removeprefix("category_") for k in expected if k.startswith("category_")
    }
    missing = set(nutrients + ["category"]) - set(table)
    if missing or table.empty:
        raise ValueError(
            f"Provide records with all input fields. Missing: {sorted(missing)}"
        )
    if not table.category.isin(categories).all():
        raise ValueError("Unknown category. Use an exact nutrition.csv category.")
    X = table[nutrients].apply(pd.to_numeric)
    if not np.isfinite(X).all().all() or (X < 0).any().any():
        raise ValueError("Enter finite, nonnegative nutrition values.")
    cats = pd.get_dummies(table.category, prefix="category", dtype=int)
    return pd.concat([X, cats], axis=1).reindex(columns=expected, fill_value=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("train")
    fit.add_argument("--output", type=Path, default=ROOT / "runs/original")
    fit.add_argument(
        "--shared-split",
        action="store_true",
        help="Use the same test rows for every regressor",
    )
    infer = commands.add_parser("predict")
    infer.add_argument("--csv", type=Path, default=ROOT / "data/example.csv")
    infer.add_argument("--model", choices=(*MODELS, "all"), default="all")
    args = parser.parse_args()
    if args.command == "train":
        train(args.output, shared=args.shared_split)
    else:
        X = encode_input(pd.read_csv(args.csv))
        keys = MODELS if args.model == "all" else [args.model]
        result = pd.DataFrame({key: predict(load_bundled(key), X) for key in keys})
        print("Estimated energy per input row (kcal)")
        print(result.to_string(index=False, float_format=lambda x: f"{x:.2f}"))


if __name__ == "__main__":
    main()
