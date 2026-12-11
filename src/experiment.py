"""Reproduce the approved Rio Airbnb benchmark and inspect errors from its frozen models."""

import argparse
import hashlib
import json
import platform
import shutil
import tempfile
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, median_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from threadpoolctl import threadpool_limits

from diagnostics import diagnose


ROOT = Path(__file__).resolve().parents[1]
REVISION = "9bc77d03f2a6bc9df04f04d6bd692e2365624d24"
URL = f"https://huggingface.co/datasets/Trungdaik/Airbnb_price_prediction_Project/resolve/{REVISION}/listings.csv.gz"
SHA256 = "e51d3af3d65fb3a7faae58c300d21b326c346d36aee1ca256dd04228bf6424b2"
SEED = 507
CATEGORIES = ["room_type", "property_type", "neighbourhood_cleansed"]
RAW_NUMERIC = ["accommodates", "bedrooms", "bathrooms", "beds", "minimum_nights", "latitude", "longitude"]
AMENITIES = ["Beachfront", "Elevator", "Kitchen"]
DERIVED = ["amenity_count", *[f"tag_{name.lower()}" for name in AMENITIES]]
NUMERIC = RAW_NUMERIC + DERIVED
LOCATION = {"latitude", "longitude", "neighbourhood_cleansed"}
CANDIDATES = ["median", "area_room_median", "ridge", "boosted"]


def verify(path):
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != SHA256:
        raise ValueError(f"SHA-256 mismatch for {path}: expected {SHA256}, got {actual}")


def get_data(offline):
    if offline is not None:
        verify(offline)
        return offline
    path = ROOT / "data" / "listings.csv.gz"
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
            partial = Path(tmp.name)
        try:
            with urlopen(URL, timeout=120) as source, partial.open("wb") as sink:
                shutil.copyfileobj(source, sink)
            verify(partial)
            partial.replace(path)
        finally:
            partial.unlink(missing_ok=True)
    verify(path)
    return path


def amenity_features(value):
    if pd.isna(value):
        return [np.nan] * len(DERIVED)
    tags = json.loads(value)
    if not isinstance(tags, list):
        raise ValueError("Expected a JSON array in amenities")
    return [len(tags), *[int(name in tags) for name in AMENITIES]]


def load_data(path):
    cols = ["id", "host_id", "price", "amenities", *RAW_NUMERIC, *CATEGORIES]
    raw = pd.read_csv(path, usecols=cols, dtype={"id": "string", "host_id": "string"})
    if raw.id.isna().any() or raw.id.duplicated().any() or raw.host_id.isna().any():
        raise ValueError("The pinned source should have unique listing IDs and complete host IDs.")
    price = pd.to_numeric(raw.price.str.replace(r"[$,]", "", regex=True).str.strip(), errors="coerce")
    eligible = np.isfinite(price) & price.gt(0)
    d = raw.loc[eligible].copy()
    d["target"] = price[eligible]
    tags = pd.DataFrame(d.amenities.map(amenity_features).to_list(), index=d.index, columns=DERIVED)
    d = pd.concat([d.drop(columns=["price", "id", "amenities"]), tags], axis=1)
    d[CATEGORIES] = d[CATEGORIES].fillna("(missing)")
    audit = {
        "raw_listings": len(raw), "raw_hosts": int(raw.host_id.nunique()),
        "eligible_listings": len(d), "eligible_hosts": int(d.host_id.nunique()),
        "missing_price": int(raw.price.isna().sum()),
        "unparseable_nonmissing_price": int((price.isna() & raw.price.notna()).sum()),
        "nonpositive_price": int(price.le(0).sum()),
        "numerical_features": NUMERIC, "categorical_features": CATEGORIES,
    }
    return d.reset_index(drop=True), audit


def split_data(data):
    # Hold out host groups, so the fractions of listings will vary.
    pool_idx, test_idx = next(GroupShuffleSplit(test_size=.15, random_state=SEED)
                              .split(data, groups=data.host_id))
    pool = data.iloc[pool_idx]
    train_idx, val_idx = next(GroupShuffleSplit(test_size=.15 / .85, random_state=SEED + 1)
                              .split(pool, groups=pool.host_id))
    parts = [pool.iloc[train_idx], pool.iloc[val_idx], data.iloc[test_idx]]
    groups = [set(part.host_id) for part in parts]
    if any(groups[i].intersection(groups[j]) for i in range(3) for j in range(i)):
        raise RuntimeError("Host leakage between splits")
    if sum(map(len, parts)) != len(data):
        raise RuntimeError("Partition does not cover all eligible listings")
    return parts


class AreaRoomMedian:
    """Prefer local medians with at least ten training examples."""

    def fit(self, X, y):
        d = X.assign(target=y)
        self.global_median = d.target.median()
        rooms = d.groupby("room_type").target.agg(["size", "median"])
        self.room = rooms.loc[rooms["size"] >= 10, "median"]
        areas = d.groupby(["neighbourhood_cleansed", "room_type"]).target.agg(["size", "median"])
        self.area = areas.loc[areas["size"] >= 10, "median"]
        return self

    def predict(self, X):
        keys = pd.MultiIndex.from_frame(X[["neighbourhood_cleansed", "room_type"]])
        local = self.area.reindex(keys).to_numpy()
        fallback = X.room_type.map(self.room).fillna(self.global_median).to_numpy()
        return np.where(np.isnan(local), fallback, local)


def model_for(name):
    if name == "median":
        return DummyRegressor(strategy="median")
    if name == "area_room_median":
        return AreaRoomMedian()
    if name == "ridge":
        numeric = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler())
        inputs = ColumnTransformer([
            ("numeric", numeric, NUMERIC),
            ("categorical", OneHotEncoder(handle_unknown="ignore", min_frequency=10), CATEGORIES),
        ])
        return make_pipeline(inputs, Ridge(alpha=10, solver="lsqr", tol=1e-6))
    if name not in {"boosted", "boosted_no_location"}:
        raise ValueError(f"Unknown model {name}")
    omit = LOCATION if name == "boosted_no_location" else set()
    nums = [c for c in NUMERIC if c not in omit]
    cats = [c for c in CATEGORIES if c not in omit]
    transform = ColumnTransformer([
        ("numeric", "passthrough", nums),
        ("category", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), cats),
    ])
    # Unseen category codes are negative, activating the estimator's missing-value route.
    estimator = HistGradientBoostingRegressor(
        loss="absolute_error", learning_rate=.08, max_iter=220, max_leaf_nodes=31,
        min_samples_leaf=25, l2_regularization=1, early_stopping=False, random_state=SEED,
        categorical_features=list(range(len(nums), len(nums) + len(cats))),
    )
    return make_pipeline(transform, estimator)


def fit_predict(name, train, evaluation):
    features = NUMERIC + CATEGORIES
    use_log = name in {"ridge", "boosted", "boosted_no_location"}
    target = np.log(train.target) if use_log else train.target
    model = model_for(name)
    model.fit(train[features], target)
    estimate = model.predict(evaluation[features])
    return np.exp(estimate) if use_log else estimate


def scores(y, estimate):
    return dict(n=len(y), mae=mean_absolute_error(y, estimate),
                median_ae=median_absolute_error(y, estimate),
                rmse=root_mean_squared_error(y, estimate), r2=r2_score(y, estimate))


def paired_gain(test, winner, baseline):
    """Percentile interval for per-listing MAE gain, keeping each test host intact."""
    delta = np.abs(test.target.to_numpy() - baseline) - np.abs(test.target.to_numpy() - winner)
    frame = pd.DataFrame({"host": test.host_id.to_numpy(), "delta": delta})
    blocks = frame.groupby("host").delta.agg(["sum", "count"]).to_numpy()
    rng = np.random.default_rng(SEED)
    gain = []
    for _ in range(2000):
        sampled = blocks[rng.integers(0, len(blocks), size=len(blocks))]
        total, count = sampled.sum(axis=0)
        gain.append(total / count)
    return {"estimate": delta.mean(), "ci95_low": np.quantile(gain, .025),
            "ci95_high": np.quantile(gain, .975), "draws": len(gain), "seed": SEED}


def group_errors(test, selected, baseline, threshold):
    actual = test.target.to_numpy()
    error = np.abs(actual - selected)
    groups = {"room_type": test.room_type.to_numpy(),
              "price_band": np.where(actual > threshold, "Above training P95", "At or below training P95")}
    rows = []
    for kind, labels in groups.items():
        for label in sorted(set(labels)):
            m = labels == label
            rows.append({
                "group_type": kind, "group": label, "n": int(m.sum()), "hosts": int(test.host_id[m].nunique()),
                "mae": error[m].mean(), "baseline_mae": np.abs(actual[m] - baseline[m]).mean(),
                "median_ae": np.median(error[m]), "actual_median": np.median(actual[m]),
                "predicted_median": np.median(selected[m]), "absolute_error_share": error[m].sum() / error.sum(),
            })
    return pd.DataFrame(rows)


def run(path, output):
    data, audit = load_data(path)
    train, val, test = split_data(data)
    audit.update({"data_url": URL, "sha256": SHA256, "group_seed_test": SEED, "group_seed_validation": SEED + 1,
                  "host_overlap": 0, "splits": {s: {"rows": len(d), "hosts": int(d.host_id.nunique())}
                  for s, d in zip(["train", "validation", "test"], [train, val, test])}})
    rows = []
    val_preds = {}
    for name in [*CANDIDATES, "boosted_no_location"]:
        val_preds[name] = fit_predict(name, train, val)
        split = "validation" if name in CANDIDATES else "validation_ablation"
        rows.append(dict(split=split, model=name, **scores(val.target, val_preds[name])))
    validation = [row for row in rows if row["split"] == "validation"]
    winner = min(validation, key=lambda row: row["mae"])["model"]
    # Freeze the choice before touching test labels. Refit all four prespecified comparators once.
    combined = pd.concat([train, val])
    test_preds = {}
    for name in CANDIDATES:
        test_preds[name] = fit_predict(name, combined, test)
        rows.append(dict(split="test", model=name, **scores(test.target, test_preds[name])))

    threshold = train.target.quantile(.95)
    audit.update({"selected": winner, "train_median": train.target.median(), "train_p95": threshold,
                  "trainval_median": combined.target.median(), "test_mae_gain_vs_median":
                  paired_gain(test, test_preds[winner], test_preds["median"]),
                  "versions": {"python": platform.python_version(), "numpy": np.__version__,
                               "pandas": pd.__version__, "scikit_learn": sklearn.__version__}})
    # These diagnostics consume frozen, out-of-sample predictions and do not fit a model.
    tables = diagnose(train, val, test, val_preds[winner], val_preds["median"], test_preds[winner], test_preds["median"])
    tables["metrics"] = pd.DataFrame(rows)
    tables["group_errors"] = group_errors(test, test_preds[winner], test_preds["median"], threshold)
    output.mkdir(parents=True, exist_ok=True)
    for key, frame in tables.items():
        frame.to_csv(output / f"{key}.csv", index=False, float_format="%.8f")
    (output / "audit.json").write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(tables["metrics"].to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"Selected {winner} by validation MAE. Wrote aggregate results to {output}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="Local copy of the exact pinned listings.csv.gz")
    parser.add_argument("--output", type=Path, default=ROOT / "results", help="Destination for aggregate tables")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(get_data(args.data), args.output)
