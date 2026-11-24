"""Offline, group-separated modelling. Nothing in Streamlit trains or deserializes a model."""
import argparse
import hashlib
import json
from pathlib import Path
import platform

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.cluster import KMeans
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, silhouette_score
from sklearn.model_selection import GridSearchCV, GroupKFold, GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

SEED = 542
MAX_ROWS = 12_000
MAX_FEATURES = 16
CANDIDATES = {
    "ridge": (lambda: Ridge(), {"ridge__alpha": [0.1, 1, 10]}),
    "random_forest": (lambda: RandomForestRegressor(n_estimators=40, max_depth=8, n_jobs=1, random_state=SEED),
                      {"randomforestregressor__min_samples_leaf": [2, 8]}),
    "gradient_boosting": (lambda: HistGradientBoostingRegressor(max_iter=60, early_stopping=False, random_state=SEED),
                          {"histgradientboostingregressor__max_leaf_nodes": [8, 16]}),
}


def split_groups(groups):
    train_validation, test = next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=SEED).split(groups, groups=groups))
    train, validation = next(GroupShuffleSplit(n_splits=1, test_size=.25, random_state=SEED + 1)
                             .split(groups.iloc[train_validation], groups=groups.iloc[train_validation]))
    return train_validation[train], train_validation[validation], test


def check_frame(frame, features, group, target=None):
    if not 120 <= len(frame) <= MAX_ROWS or not 1 <= len(features) <= MAX_FEATURES:
        raise ValueError("Expected 120–12,000 rows and 1–16 predictors")
    reserved = {group, target}
    if len(set(features)) != len(features) or reserved.intersection(features):
        raise ValueError("Features must exclude target and split group")
    if not set(features + [group] + ([target] if target else [])).issubset(frame):
        raise ValueError("Unknown modelling field")
    if frame[group].isna().any() or frame[group].nunique() < 12:
        raise ValueError("Provide at least twelve non-missing, independent split groups")
    x = frame[features].astype(float)
    if np.isinf(x.to_numpy()).any() or x.isna().all().any():
        raise ValueError("Predictors must be finite numeric columns with observed values")
    return x


def fit_regression(frame, *, features, target, group, target_provenance, source_sha256):
    if len(target_provenance.strip()) < 25:
        raise ValueError("Document target provenance and why the features precede it")
    x = check_frame(frame, features, group, target)
    y = frame[target].astype(float)
    if not np.isfinite(y).all() or y.nunique() < 6:
        raise ValueError("The target must be independently observed, finite, and nonconstant")
    train, validation, test = split_groups(frame[group])
    for name in features:
        predictor, target_values = x[name].iloc[train], y.iloc[train]
        valid = predictor.notna()
        if valid.sum() >= 6 and abs(predictor[valid].corr(target_values[valid])) > .99999:
            raise ValueError("A predictor duplicates or nearly duplicates the target")
    fitted = {}
    with threadpool_limits(limits=1):
        for name, (factory, grid) in CANDIDATES.items():
            pipeline = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(), factory())
            search = GridSearchCV(pipeline, grid, cv=GroupKFold(n_splits=3), scoring="neg_mean_absolute_error", n_jobs=1)
            search.fit(x.iloc[train], y.iloc[train], groups=frame[group].iloc[train])
            error = mean_absolute_error(y.iloc[validation], search.predict(x.iloc[validation]))
            fitted[name] = (error, search.best_estimator_, search.best_params_, -search.best_score_)
        winner = min(fitted, key=lambda name: (fitted[name][0], name))
        error, model, params, cv_error = fitted[winner]
        baseline = DummyRegressor(strategy="median").fit(x.iloc[train], y.iloc[train])
        predictions = model.predict(x.iloc[test])
        baseline_mae = float(mean_absolute_error(y.iloc[test], baseline.predict(x.iloc[test])))
        test_mae = float(mean_absolute_error(y.iloc[test], predictions))
        importance = permutation_importance(model, x.iloc[test], y.iloc[test], n_repeats=4,
                                            random_state=SEED, scoring="neg_mean_absolute_error", n_jobs=1)
    metadata = dict(algorithm=winner, features=features, target=target, group=group,
                    target_provenance=target_provenance, source_sha256=source_sha256, seed=SEED,
                    python=platform.python_version(), sklearn=sklearn.__version__, params=params,
                    grouped_cv_mae=float(cv_error), validation_mae=float(error),
                    test_mae=test_mae, baseline_mae=baseline_mae, test_r2=float(r2_score(y.iloc[test], predictions)),
                    exceeds_baseline=bool(test_mae < baseline_mae),
                    sample_sizes=dict(train=len(train), validation=len(validation), test=len(test)),
                    split_groups={key: sorted(map(str, frame[group].iloc[indices].unique()))
                                  for key, indices in zip(("train", "validation", "test"), (train, validation, test))},
                    permutation_importance=dict(zip(features, importance.importances_mean.tolist())))
    return model, metadata


def fit_clustering(frame, *, features, group, clusters):
    """Exploratory held-out clustering with a frozen train-only preprocessing pipeline."""
    if not 2 <= clusters <= 6:
        raise ValueError("Choose two to six clusters")
    x = check_frame(frame, features, group)
    train, validation, test = split_groups(frame[group])
    with threadpool_limits(limits=1):
        pipeline = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                 KMeans(n_clusters=clusters, random_state=SEED, n_init=10, max_iter=100))
        pipeline.fit(x.iloc[train])
        scores = {}
        for label, indices in (("validation", validation), ("test", test)):
            values = x.iloc[indices]
            labels = pipeline.predict(values)
            scores[label] = (float(silhouette_score(pipeline[:-1].transform(values), labels, sample_size=min(len(values), 500),
                                                    random_state=SEED)) if 1 < len(set(labels)) < len(values) else None)
    return pipeline, scores


def save_artifact(directory, model, metadata):
    directory.mkdir(parents=True, exist_ok=False)
    path = directory / "model.joblib"
    joblib.dump(model, path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    version = hashlib.sha256(json.dumps(metadata, sort_keys=True).encode() + digest.encode()).hexdigest()
    (directory / "metadata.json").write_text(json.dumps(
        {**metadata, "version": version, "model_sha256": digest}, allow_nan=False, indent=2))


def predict_trusted(directory, rows, *, version):
    """Call only on an operator-trusted artifact directory, never an uploaded artifact."""
    metadata = json.loads((directory / "metadata.json").read_text())
    path = directory / "model.joblib"
    if (metadata["version"] != version or not metadata["exceeds_baseline"]
            or metadata["sklearn"] != sklearn.__version__
            or hashlib.sha256(path.read_bytes()).hexdigest() != metadata["model_sha256"]):
        raise ValueError("Artifact version, integrity or evaluation gate failed")
    if len(rows) > 500 or not set(metadata["features"]).issubset(rows):
        raise ValueError("Prediction inputs do not match the artifact")
    with threadpool_limits(limits=1):
        return joblib.load(path).predict(rows[metadata["features"]].astype(float))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("artifact", type=Path)
    parser.add_argument("--target", required=True)
    parser.add_argument("--features", nargs="+", required=True)
    parser.add_argument("--group", required=True)
    parser.add_argument("--target-provenance", required=True)
    args = parser.parse_args()
    if args.csv.stat().st_size > 15 * 1024 * 1024:
        parser.error("Training file exceeds 15 MiB")
    frame = pd.read_csv(args.csv, nrows=MAX_ROWS+1)
    model, metadata = fit_regression(frame, features=args.features, target=args.target, group=args.group,
                                     target_provenance=args.target_provenance,
                                     source_sha256=hashlib.sha256(args.csv.read_bytes()).hexdigest())
    save_artifact(args.artifact, model, metadata)


if __name__ == "__main__":
    main()
