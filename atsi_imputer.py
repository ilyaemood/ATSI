"""ATSI v2: adaptive, target-specific imputation without distance-based neighbour estimators.

The implementation is deliberately tabular and non-causal. It compares simple,
linear and tree-based learners separately for each target column. All learned
preprocessing and feature screening live inside CV pipelines to reduce leakage.
"""
from __future__ import annotations

import re
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
)
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import balanced_accuracy_score, mean_absolute_error
from sklearn.model_selection import (
    KFold,
    StratifiedKFold,
    GroupKFold,
    StratifiedGroupKFold,
    TimeSeriesSplit,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

_MISSING_TOKENS = {"", "na", "n/a", "nan", "null", "none", "<na>", "nat"}
_ID_NAME = re.compile(
    r"(^|[_\W])(id|uuid|guid|key|serial|national[_-]?code|customer[_-]?code|"
    r"patient[_-]?(id|number)|record[_-]?(id|number)|account[_-]?number)([_\W]|$)",
    re.I,
)
_INDICATOR_PREFIX = "__atsi_missing_"


def _as_string_columns(frame: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")
    out = frame.copy()
    if out.columns.has_duplicates:
        raise ValueError("Duplicate column names are not supported. Rename them first.")
    converted = [str(c) for c in out.columns]
    if len(set(converted)) != len(converted):
        raise ValueError("Column names collide after conversion to strings.")
    out.columns = converted
    return out


def _clean_frame(frame: pd.DataFrame) -> pd.DataFrame:
    out = _as_string_columns(frame)
    for col in out.columns:
        s = out[col]
        if pd.api.types.is_object_dtype(s) or isinstance(s.dtype, (pd.StringDtype, pd.CategoricalDtype)):
            out[col] = s.map(
                lambda v: np.nan
                if isinstance(v, str) and v.strip().lower() in _MISSING_TOKENS
                else v
            )
        if pd.api.types.is_numeric_dtype(out[col]):
            out[col] = pd.to_numeric(out[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
    return out


def _category_token(value: Any) -> str:
    """Type-aware category token so integer 1 and string '1' remain distinct."""
    if pd.isna(value):
        return "__MISSING__"
    if isinstance(value, np.generic):
        value = value.item()
    return f"{type(value).__name__}::{value!r}"


def _collapse_rare_categories(x: pd.Series, min_count: int = 3, max_categories: int = 100) -> pd.Series:
    s = x.map(_category_token)
    counts = s.value_counts(dropna=False)
    keep = set(counts[counts >= min_count].index.astype(str))
    if len(keep) > max_categories - 1:
        keep = set(counts.head(max_categories - 1).index.astype(str))
    return s.astype(str).where(s.astype(str).isin(keep), "__RARE__")


def _mutual_information_one(
    x: pd.Series, y: pd.Series | np.ndarray, target_kind: str, random_state: int
) -> float:
    """Univariate MI used only as a screening/ranking signal, never as proof of causality."""
    from pandas.api.types import is_numeric_dtype

    x = pd.Series(x)
    y_arr = np.asarray(y)
    if x.notna().sum() < 5 or pd.Series(y_arr).nunique(dropna=True) < 2:
        return 0.0

    if is_numeric_dtype(x):
        z = pd.to_numeric(x, errors="coerce").replace([np.inf, -np.inf], np.nan)
        med = z.median()
        if pd.isna(med):
            return 0.0
        arr = z.fillna(float(med)).to_numpy(dtype=float).reshape(-1, 1)
        discrete = bool(z.nunique(dropna=True) <= 10)
    else:
        z = _collapse_rare_categories(x)
        arr = pd.factorize(z, sort=True)[0].astype(float).reshape(-1, 1)
        discrete = True

    if target_kind == "numeric":
        yy = pd.to_numeric(pd.Series(y_arr), errors="coerce").to_numpy(dtype=float)
        valid = np.isfinite(yy)
        if valid.sum() < 5 or np.nanstd(yy[valid]) == 0:
            return 0.0
        score = mutual_info_regression(
            arr[valid], yy[valid], discrete_features=[discrete], random_state=random_state
        )[0]
    else:
        yy = pd.factorize(pd.Series(y_arr).astype("object"), sort=True)[0]
        if np.unique(yy).size < 2:
            return 0.0
        score = mutual_info_classif(
            arr, yy, discrete_features=[discrete], random_state=random_state
        )[0]
    return max(0.0, float(score))


class TargetFeatureSelector(BaseEstimator, TransformerMixin):
    """Fold-local feature ranking with MI; supports all-feature and screened variants."""

    def __init__(
        self,
        source_map: dict[str, str],
        target_kind: str,
        max_features: int = 20,
        max_all_features: int = 80,
        mode: str = "mi",
        random_state: int = 42,
    ):
        self.source_map = source_map
        self.target_kind = target_kind
        self.max_features = max_features
        self.max_all_features = max_all_features
        self.mode = mode
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any):
        X = pd.DataFrame(X).copy()
        grouped: dict[str, list[str]] = {}
        for token in X.columns:
            source = self.source_map.get(str(token), str(token))
            grouped.setdefault(source, []).append(str(token))

        scores: dict[str, float] = {}
        for source, tokens in grouped.items():
            scores[source] = max(
                _mutual_information_one(X[token], y, self.target_kind, self.random_state)
                for token in tokens
            )
        ranked = sorted(grouped, key=lambda col: (-scores[col], col))
        if self.mode == "mi":
            chosen = ranked[: min(int(self.max_features), len(ranked))]
        elif self.mode == "all":
            chosen = ranked[: min(int(self.max_all_features), len(ranked))]
        else:
            raise ValueError("mode must be 'mi' or 'all'.")
        chosen_set = set(chosen)
        self.selected_features_ = [
            str(c) for c in X.columns if self.source_map.get(str(c), str(c)) in chosen_set
        ]
        self.feature_scores_ = scores
        self.ranked_sources_ = ranked
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X: pd.DataFrame):
        X = pd.DataFrame(X)
        return X.loc[:, self.selected_features_].copy()


class MixedTypePreprocessor(BaseEstimator, TransformerMixin):
    """Median-impute/scale numeric variables and one-hot encode categorical variables."""

    def __init__(self, schema: dict[str, str], source_map: dict[str, str], scale_numeric: bool = True):
        self.schema = schema
        self.source_map = source_map
        self.scale_numeric = scale_numeric

    def _prepare(self, X: pd.DataFrame) -> pd.DataFrame:
        X = pd.DataFrame(X).copy()
        for c in X.columns:
            source = self.source_map.get(str(c), str(c))
            if str(c).startswith(_INDICATOR_PREFIX) or self.schema.get(source) == "numeric":
                X[c] = pd.to_numeric(X[c], errors="coerce")
            else:
                X[c] = X[c].map(lambda v: "__MISSING__" if pd.isna(v) else _category_token(v)).astype(object)
        return X

    def fit(self, X: pd.DataFrame, y=None):
        X = self._prepare(pd.DataFrame(X))
        numeric, categorical = [], []
        for c in X.columns:
            source = self.source_map.get(str(c), str(c))
            if str(c).startswith(_INDICATOR_PREFIX) or self.schema.get(source) == "numeric":
                numeric.append(str(c))
            else:
                categorical.append(str(c))
        transformers = []
        if numeric:
            num_steps: list[tuple[str, Any]] = [("impute", SimpleImputer(strategy="median", keep_empty_features=True))]
            if self.scale_numeric:
                num_steps.append(("scale", StandardScaler()))
            transformers.append(("num", Pipeline(num_steps), numeric))
        if categorical:
            transformers.append((
                "cat",
                Pipeline([
                    ("impute", SimpleImputer(strategy="constant", fill_value="__MISSING__", keep_empty_features=True)),
                    ("onehot", OneHotEncoder(
                        handle_unknown="ignore", min_frequency=2, max_categories=30,
                        sparse_output=False, dtype=np.float32,
                    )),
                ]),
                categorical,
            ))
        if not transformers:
            raise ValueError("No predictor features remain after feature selection.")
        self.transformer_ = ColumnTransformer(transformers, remainder="drop", sparse_threshold=0.0)
        self.transformer_.fit(X, y)
        self.feature_names_in_ = list(X.columns)
        self.numeric_columns_ = numeric
        self.categorical_columns_ = categorical
        return self

    def transform(self, X: pd.DataFrame):
        X = self._prepare(pd.DataFrame(X).loc[:, self.feature_names_in_].copy())
        return self.transformer_.transform(X)


class NativeHistPreprocessor(BaseEstimator, TransformerMixin):
    """Keep NaNs native and cast categorical features to pandas category for HistGB."""

    def __init__(self, schema: dict[str, str], source_map: dict[str, str], max_categories: int = 200):
        self.schema = schema
        self.source_map = source_map
        self.max_categories = max_categories

    def fit(self, X: pd.DataFrame, y=None):
        X = pd.DataFrame(X)
        self.feature_names_in_ = list(X.columns)
        self.categorical_levels_: dict[str, list[str]] = {}
        self.numeric_columns_: list[str] = []
        self.categorical_columns_: list[str] = []
        for c in self.feature_names_in_:
            source = self.source_map.get(str(c), str(c))
            if str(c).startswith(_INDICATOR_PREFIX) or self.schema.get(source) == "numeric":
                self.numeric_columns_.append(str(c))
            else:
                self.categorical_columns_.append(str(c))
                s = X[c].map(lambda v: np.nan if pd.isna(v) else _category_token(v))
                counts = s.value_counts(dropna=True)
                levels = counts.head(max(1, int(self.max_categories) - 1)).index.astype(str).tolist()
                if "__OTHER__" not in levels:
                    levels.append("__OTHER__")
                self.categorical_levels_[str(c)] = levels
        return self

    def transform(self, X: pd.DataFrame):
        X = pd.DataFrame(X).loc[:, self.feature_names_in_]
        out = pd.DataFrame(index=X.index)
        for c in self.numeric_columns_:
            out[c] = pd.to_numeric(X[c], errors="coerce").astype(float)
        for c in self.categorical_columns_:
            levels = self.categorical_levels_[c]
            s = X[c].map(lambda v: np.nan if pd.isna(v) else _category_token(v))
            known = set(levels)
            s = s.map(lambda v: np.nan if pd.isna(v) else (str(v) if str(v) in known else "__OTHER__"))
            out[c] = pd.Categorical(s, categories=levels)
        return out


@dataclass
class TargetModel:
    target: str
    kind: str
    model: Any
    algorithm: str
    features: list[str]
    feature_scores: dict[str, float]
    cv_loss: Optional[float]
    cv_se: Optional[float]
    observed_count: int
    fallback: Any
    notes: list[str] = field(default_factory=list)
    candidate_losses: dict[str, float] = field(default_factory=dict)
    candidate_standard_errors: dict[str, float] = field(default_factory=dict)
    label_encoder: Optional[LabelEncoder] = None
    class_value_map: Optional[dict[str, Any]] = None
    permutation_importance: dict[str, dict[str, float]] = field(default_factory=dict)


class AdaptiveTargetSpecificImputer:
    """Target-specific imputer using only linear and tree-based predictive models.

    Numeric columns remain numeric by default. Declare numeric-coded categories in
    categorical_columns. Date/time, free text, structural missingness and causal tasks
    need explicit domain-specific handling outside this estimator.
    """

    def __init__(
        self,
        target_columns: Optional[list[str]] = None,
        exclude_columns: Optional[list[str]] = None,
        keep_columns: Optional[list[str]] = None,
        numeric_columns: Optional[list[str]] = None,
        categorical_columns: Optional[list[str]] = None,
        target_kinds: Optional[dict[str, str]] = None,
        max_features: int = 20,
        max_all_features: int = 80,
        min_rows_for_search: int = 40,
        cv_folds: int = 5,
        n_jobs: int = 1,
        max_cv_rows: int = 5000,
        random_state: int = 42,
        auto_exclude_ids: bool = True,
        include_missingness_indicators: bool = True,
        use_one_se_rule: bool = True,
        permutation_repeats: int = 2,
        cv_strategy: str = "random",
        group_column: Optional[str] = None,
        time_column: Optional[str] = None,
    ):
        self.target_columns = [str(c) for c in target_columns] if target_columns is not None else None
        self.exclude_columns = [str(c) for c in (exclude_columns or [])]
        self.keep_columns = [str(c) for c in (keep_columns or [])]
        self.numeric_columns = [str(c) for c in (numeric_columns or [])]
        self.categorical_columns = [str(c) for c in (categorical_columns or [])]
        self.target_kinds = {str(k): v for k, v in (target_kinds or {}).items()}
        self.max_features = max(1, int(max_features))
        self.max_all_features = max(1, int(max_all_features))
        self.min_rows_for_search = max(12, int(min_rows_for_search))
        self.cv_folds = max(2, min(10, int(cv_folds)))
        self.n_jobs = int(n_jobs)
        self.max_cv_rows = max(100, int(max_cv_rows))
        self.random_state = int(random_state)
        self.auto_exclude_ids = bool(auto_exclude_ids)
        self.include_missingness_indicators = bool(include_missingness_indicators)
        self.use_one_se_rule = bool(use_one_se_rule)
        self.permutation_repeats = max(1, int(permutation_repeats))
        self.cv_strategy = str(cv_strategy).lower()
        self.group_column = str(group_column) if group_column is not None else None
        self.time_column = str(time_column) if time_column is not None else None
        self.models_: dict[str, TargetModel] = {}
        self.report_: Optional[pd.DataFrame] = None
        self.candidate_report_: Optional[pd.DataFrame] = None
        self.schema_: dict[str, str] = {}
        self.columns_: list[str] = []
        self.excluded_detected_: list[str] = []
        self.indicator_map_: dict[str, str] = {}
        self.source_map_: dict[str, str] = {}
        self._fitted = False

    def _prepare_input(self, X: pd.DataFrame) -> pd.DataFrame:
        frame = _clean_frame(X)
        numeric_names = set(self.numeric_columns) | {k for k, v in self.target_kinds.items() if v == "numeric"}
        for c in numeric_names & set(frame.columns):
            frame[c] = pd.to_numeric(frame[c], errors="coerce").replace([np.inf, -np.inf], np.nan)
        if self.cv_strategy == "time" and self.time_column in frame.columns:
            time_values = frame[self.time_column]
            if not (pd.api.types.is_datetime64_any_dtype(time_values) or pd.api.types.is_numeric_dtype(time_values)):
                parsed = pd.to_datetime(time_values, errors="coerce", utc=True)
                if parsed.isna().any():
                    raise ValueError(f"time_column={self.time_column!r} must be numeric or parseable as datetimes without missing values.")
                frame[self.time_column] = parsed
        return frame

    def _validate_configuration(self, frame: pd.DataFrame) -> None:
        if self.cv_strategy not in {"random", "group", "time"}:
            raise ValueError("cv_strategy must be 'random', 'group' or 'time'.")
        if self.group_column and self.time_column:
            raise ValueError("Choose group_column or time_column, not both.")
        if self.cv_strategy == "group" and not self.group_column:
            raise ValueError("cv_strategy='group' requires group_column.")
        if self.cv_strategy == "time" and not self.time_column:
            raise ValueError("cv_strategy='time' requires time_column.")
        if self.cv_strategy == "random" and (self.group_column or self.time_column):
            raise ValueError("Set cv_strategy='group' or 'time' when using group_column/time_column.")
        datetime_cols = [c for c in frame.columns if pd.api.types.is_datetime64_any_dtype(frame[c])]
        disallowed_datetime = [c for c in datetime_cols if c != self.time_column and c not in set(self.exclude_columns)]
        if disallowed_datetime:
            raise ValueError(
                f"Datetime columns require feature engineering or exclusion: {disallowed_datetime}. "
                "Convert them to meaningful elapsed/cyclic features or add them to exclude_columns. "
                "A datetime column may be used as time_column for chronological validation."
            )
        numeric, categorical = set(self.numeric_columns), set(self.categorical_columns)
        if numeric & categorical:
            raise ValueError(f"Columns cannot be both numeric and categorical: {sorted(numeric & categorical)}")
        configured = numeric | categorical | set(self.exclude_columns) | set(self.keep_columns) | set(self.target_kinds)
        if self.group_column:
            configured.add(self.group_column)
        if self.time_column:
            configured.add(self.time_column)
        unknown = configured - set(frame.columns)
        if unknown:
            raise ValueError(f"Configured columns not found: {sorted(unknown)}")
        if self.group_column in set(self.target_columns or []):
            raise ValueError("group_column cannot be an imputation target.")
        if self.time_column in set(self.target_columns or []):
            raise ValueError("time_column cannot be an imputation target.")
        invalid_kinds = {k: v for k, v in self.target_kinds.items() if v not in {"numeric", "categorical"}}
        if invalid_kinds:
            raise ValueError(f"target_kinds values must be 'numeric' or 'categorical': {invalid_kinds}")

    def _infer_schema(self, frame: pd.DataFrame) -> dict[str, str]:
        result = {}
        numeric, categorical = set(self.numeric_columns), set(self.categorical_columns)
        for c in frame.columns:
            if c in self.target_kinds:
                result[c] = self.target_kinds[c]
            elif c in categorical:
                result[c] = "categorical"
            elif c in numeric:
                result[c] = "numeric"
            elif pd.api.types.is_bool_dtype(frame[c]) or not pd.api.types.is_numeric_dtype(frame[c]):
                result[c] = "categorical"
            else:
                result[c] = "numeric"
        return result

    def _detect_ids(self, frame: pd.DataFrame) -> set[str]:
        detected: set[str] = set()
        if not self.auto_exclude_ids:
            return detected
        explicit_exclude, keep = set(self.exclude_columns), set(self.keep_columns)
        for c in frame.columns:
            if c in explicit_exclude or c in keep:
                continue
            if _ID_NAME.search(str(c)):
                detected.add(c)
        return detected

    def _target_kind(self, y: pd.Series, target: str) -> str:
        if target in self.target_kinds:
            return self.target_kinds[target]
        if target in self.categorical_columns or pd.api.types.is_bool_dtype(y) or not pd.api.types.is_numeric_dtype(y):
            return "categorical"
        # Crucial: low-cardinality numeric columns stay numeric unless explicitly declared categorical.
        return "numeric"

    @staticmethod
    def _fallback(y: pd.Series, kind: str) -> Any:
        if kind == "numeric":
            vals = pd.to_numeric(y, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
            return float(vals.median()) if not vals.empty else np.nan
        mode = y.mode(dropna=True)
        return mode.iloc[0] if not mode.empty else np.nan

    def _make_feature_frame(self, frame: pd.DataFrame, predictors: list[str]) -> pd.DataFrame:
        data: dict[str, Any] = {}
        self.indicator_map_ = {}
        self.source_map_ = {}
        for i, col in enumerate(predictors):
            token = f"{_INDICATOR_PREFIX}{i:04d}"
            values = frame[col]
            data[col] = values.copy()
            self.source_map_[col] = col
            if self.include_missingness_indicators:
                data[token] = values.isna().astype(np.int8)
                self.source_map_[token] = col
                self.indicator_map_[token] = col
        return pd.DataFrame(data, index=frame.index)

    @staticmethod
    def _baseline(kind: str) -> str:
        return "median_baseline" if kind == "numeric" else "mode_baseline"

    def _candidate_specs(self, kind: str) -> list[dict[str, Any]]:
        seed = self.random_state
        if kind == "numeric":
            models = [
                ("ridge", Ridge(alpha=10.0), 1, "linear"),
                ("extra_trees", ExtraTreesRegressor(
                    n_estimators=100, min_samples_leaf=2, max_features=1.0,
                    n_jobs=1, random_state=seed,
                ), 2, "tree"),
                ("hist_gradient_boosting", HistGradientBoostingRegressor(
                    max_iter=100, learning_rate=0.06, max_leaf_nodes=15,
                    min_samples_leaf=15, l2_regularization=1.0,
                    categorical_features="from_dtype", early_stopping=True,
                    random_state=seed,
                ), 3, "hist"),
            ]
        else:
            models = [
                ("logistic_regression", LogisticRegression(
                    max_iter=1200, C=1.0, class_weight="balanced",
                ), 1, "linear"),
                ("extra_trees", ExtraTreesClassifier(
                    n_estimators=100, min_samples_leaf=2, max_features=1.0,
                    class_weight="balanced", n_jobs=1, random_state=seed,
                ), 2, "tree"),
                ("hist_gradient_boosting", HistGradientBoostingClassifier(
                    max_iter=100, learning_rate=0.06, max_leaf_nodes=15,
                    min_samples_leaf=15, l2_regularization=1.0,
                    categorical_features="from_dtype", early_stopping=True,
                    random_state=seed,
                ), 3, "hist"),
            ]
        specs: list[dict[str, Any]] = []
        for name, estimator, complexity, family in models:
            # Linear models use the screened set; tree models also test a broad set to
            # retain interaction signals that can have weak univariate MI.
            modes = ("mi", "all") if family in {"tree", "hist"} else ("mi",)
            for mode in modes:
                specs.append({
                    "name": f"{name}_{mode}",
                    "estimator": estimator,
                    "complexity": complexity + (0 if mode == "mi" else 0.15),
                    "family": family,
                    "selection_mode": mode,
                })
        return specs

    def _make_pipeline(self, spec: dict[str, Any], kind: str) -> Pipeline:
        selector = TargetFeatureSelector(
            source_map=self.source_map_,
            target_kind=kind,
            max_features=self.max_features,
            max_all_features=self.max_all_features,
            mode=spec["selection_mode"],
            random_state=self.random_state,
        )
        if spec["family"] == "hist":
            preprocessor: BaseEstimator = NativeHistPreprocessor(
                schema=self.schema_, source_map=self.source_map_
            )
        else:
            preprocessor = MixedTypePreprocessor(
                schema=self.schema_, source_map=self.source_map_,
                scale_numeric=(spec["family"] == "linear"),
            )
        return Pipeline([
            ("select", selector),
            ("preprocess", preprocessor),
            ("model", clone(spec["estimator"])),
        ])

    def _cross_validated_permutation_importance(
        self,
        spec: dict[str, Any],
        kind: str,
        X_cv: pd.DataFrame,
        y_cv: pd.Series,
        splitter: Any,
        groups_cv: Optional[pd.Series],
    ) -> dict[str, dict[str, float]]:
        """Grouped permutation importance measured on validation folds.

        A raw feature and its missingness indicator are permuted together so the
        model sees a coherent shuffled feature group. Importance is increase in
        held-out loss; positive values mean the feature helped the fitted model.
        """
        values: dict[str, list[float]] = {}
        selected_counts: dict[str, int] = {}
        folds_seen = 0
        split_iter = splitter.split(X_cv, y_cv, groups_cv)
        for fold_no, (train_idx, valid_idx) in enumerate(split_iter):
            if len(train_idx) == 0 or len(valid_idx) == 0:
                continue
            X_train = X_cv.iloc[train_idx].copy()
            X_valid = X_cv.iloc[valid_idx].copy()
            y_train = y_cv.iloc[train_idx]
            y_valid = y_cv.iloc[valid_idx]
            fold_model = self._make_pipeline(spec, kind)
            try:
                with threadpool_limits(limits=1):
                    fold_model.fit(X_train, y_train)
                    base_pred = fold_model.predict(X_valid)
            except Exception:
                continue
            if kind == "numeric":
                base_loss = float(mean_absolute_error(y_valid, base_pred))
            else:
                base_loss = float(1.0 - balanced_accuracy_score(y_valid, base_pred))
            selector = fold_model.named_steps["select"]
            selected_sources = sorted({
                self.source_map_.get(name, name) for name in selector.selected_features_
            })
            for source in selected_sources:
                group_columns = [
                    col for col in X_valid.columns
                    if self.source_map_.get(str(col), str(col)) == source
                ]
                if not group_columns:
                    continue
                selected_counts[source] = selected_counts.get(source, 0) + 1
                bucket = values.setdefault(source, [])
                for repeat in range(self.permutation_repeats):
                    rng = np.random.default_rng(self.random_state + fold_no * 1009 + repeat * 9176)
                    order = rng.permutation(len(X_valid))
                    shuffled = X_valid.copy()
                    for col in group_columns:
                        shuffled[col] = X_valid[col].to_numpy()[order]
                    try:
                        with threadpool_limits(limits=1):
                            permuted_pred = fold_model.predict(shuffled)
                    except Exception:
                        continue
                    if kind == "numeric":
                        permuted_loss = float(mean_absolute_error(y_valid, permuted_pred))
                    else:
                        permuted_loss = float(1.0 - balanced_accuracy_score(y_valid, permuted_pred))
                    bucket.append(permuted_loss - base_loss)
            folds_seen += 1

        result: dict[str, dict[str, float]] = {}
        for feature, deltas in values.items():
            if not deltas:
                continue
            result[feature] = {
                "mean_loss_increase": float(np.mean(deltas)),
                "std_loss_increase": float(np.std(deltas, ddof=1)) if len(deltas) > 1 else 0.0,
                "fold_selection_frequency": float(selected_counts.get(feature, 0) / max(folds_seen, 1)),
                "n_permutations": float(len(deltas)),
            }
        return result

    def _fit_target(self, frame: pd.DataFrame, target: str, predictors: list[str]) -> TargetModel:
        observed_mask = frame[target].notna().to_numpy()
        y_raw = frame.loc[observed_mask, target].reset_index(drop=True)
        kind = self._target_kind(y_raw, target)
        fallback = self._fallback(y_raw, kind)
        notes: list[str] = []
        if len(y_raw) == 0:
            return TargetModel(target, kind, None, "not_imputable_all_missing", [], {}, None, None, 0, np.nan,
                               ["Target is entirely missing; no value is fabricated."])
        class_value_map = None
        if kind == "categorical":
            class_tokens = y_raw.map(_category_token)
            class_value_map = {token: value for token, value in zip(class_tokens, y_raw)}
            encoder = LabelEncoder()
            y = pd.Series(encoder.fit_transform(class_tokens))
        else:
            encoder = None
            y = pd.to_numeric(y_raw, errors="coerce").reset_index(drop=True)
            valid = y.notna().to_numpy()
            if not valid.all():
                y = y.loc[valid].reset_index(drop=True)
                observed_positions = np.flatnonzero(observed_mask)[valid]
                X_rows = frame.iloc[observed_positions].reset_index(drop=True)
            else:
                X_rows = frame.loc[observed_mask].reset_index(drop=True)
        if kind == "categorical":
            X_rows = frame.loc[observed_mask].reset_index(drop=True)

        # Keep folds valid for repeated entities and chronological data.
        if self.cv_strategy == "time":
            time_values = X_rows[self.time_column]
            if time_values.isna().any():
                raise ValueError(f"Missing timestamps in time_column={self.time_column!r} among observed target rows.")
            order = np.argsort(time_values.to_numpy(), kind="stable")
            X_rows = X_rows.iloc[order].reset_index(drop=True)
            y = y.iloc[order].reset_index(drop=True)
        if self.cv_strategy == "group":
            if X_rows[self.group_column].isna().any():
                raise ValueError(f"Missing group identifiers in group_column={self.group_column!r} among observed target rows.")
            groups_all = X_rows[self.group_column].reset_index(drop=True)
            if groups_all.nunique() < 2:
                notes.append("Fewer than two distinct groups; supervised group validation is not possible, so baseline used.")
                return TargetModel(target, kind, None, self._baseline(kind), [], {}, None, None, len(y), fallback, notes, label_encoder=encoder, class_value_map=class_value_map)
        else:
            groups_all = None

        if len(y) < self.min_rows_for_search:
            notes.append(f"Only {len(y)} observed target rows; model search skipped and {self._baseline(kind)} used.")
            return TargetModel(target, kind, None, self._baseline(kind), [], {}, None, None, len(y), fallback, notes, label_encoder=encoder, class_value_map=class_value_map)
        if kind == "categorical":
            counts = y.value_counts()
            if y.nunique() < 2 or int(counts.min()) < 2:
                notes.append("Insufficient class diversity/frequency for reliable CV; mode baseline used.")
                return TargetModel(target, kind, None, "mode_baseline", [], {}, None, None, len(y), fallback, notes, label_encoder=encoder, class_value_map=class_value_map)
        if not predictors:
            notes.append("No eligible predictor columns; univariate baseline used.")
            return TargetModel(target, kind, None, self._baseline(kind), [], {}, None, None, len(y), fallback, notes, label_encoder=encoder, class_value_map=class_value_map)

        X_all = self._make_feature_frame(X_rows, predictors).reset_index(drop=True)
        cv_idx = np.arange(len(y))
        if len(y) > self.max_cv_rows and self.cv_strategy == "random":
            if kind == "categorical":
                cv_idx, _ = train_test_split(
                    cv_idx, train_size=self.max_cv_rows, stratify=y,
                    random_state=self.random_state,
                )
            else:
                rng = np.random.default_rng(self.random_state)
                cv_idx = np.sort(rng.choice(cv_idx, size=self.max_cv_rows, replace=False))
            notes.append(
                f"CV model comparison sampled {len(cv_idx)} of {len(y)} observed target rows; selected estimator refit on all observed rows."
            )
        elif len(y) > self.max_cv_rows and self.cv_strategy in {"group", "time"}:
            notes.append("max_cv_rows was not applied because group/time validation must preserve group or chronological structure.")
        X_cv = X_all.iloc[cv_idx].reset_index(drop=True)
        y_cv = y.iloc[cv_idx].reset_index(drop=True)
        groups_cv = groups_all.iloc[cv_idx].reset_index(drop=True) if groups_all is not None else None
        if self.cv_strategy == "time":
            n_splits = min(self.cv_folds, max(2, len(y_cv) - 1))
            splitter = TimeSeriesSplit(n_splits=n_splits)
        elif self.cv_strategy == "group":
            n_groups = int(groups_cv.nunique())
            n_splits = min(self.cv_folds, n_groups)
            if kind == "categorical" and y_cv.nunique() > 1:
                splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=self.random_state)
            else:
                splitter = GroupKFold(n_splits=n_splits)
        elif kind == "numeric":
            splitter = KFold(n_splits=min(self.cv_folds, len(y_cv)), shuffle=True, random_state=self.random_state)
        else:
            min_class = int(y_cv.value_counts().min())
            if min_class < 2:
                notes.append("CV sample has a class with fewer than two rows; mode baseline used.")
                return TargetModel(target, kind, None, "mode_baseline", [], {}, None, None, len(y), fallback, notes, label_encoder=encoder, class_value_map=class_value_map)
            splitter = StratifiedKFold(
                n_splits=min(self.cv_folds, min_class), shuffle=True, random_state=self.random_state
            )
        if kind == "numeric":
            scoring = "neg_mean_absolute_error"
        else:
            scoring = "balanced_accuracy"

        baseline_name = self._baseline(kind)
        baseline_estimator = DummyRegressor(strategy="median") if kind == "numeric" else DummyClassifier(strategy="prior")
        try:
            with threadpool_limits(limits=1):
                baseline_scores = np.asarray(cross_val_score(
                    baseline_estimator, np.zeros((len(y_cv), 1)), y_cv,
                    cv=splitter, scoring=scoring, n_jobs=self.n_jobs, error_score=np.nan,
                    groups=groups_cv,
                ), dtype=float)
        except Exception as exc:
            notes.append(f"Validation split could not be evaluated ({type(exc).__name__}: {exc}); safe baseline used.")
            return TargetModel(target, kind, None, self._baseline(kind), [], {}, None, None, len(y), fallback, notes, label_encoder=encoder, class_value_map=class_value_map)
        losses = -baseline_scores if kind == "numeric" else 1.0 - baseline_scores
        results: list[dict[str, Any]] = []
        candidate_scores: dict[str, list[float]] = {baseline_name: losses.tolist()}
        results.append({
            "name": baseline_name,
            "mean_loss": float(np.nanmean(losses)),
            "se_loss": float(np.nanstd(losses, ddof=1) / np.sqrt(np.isfinite(losses).sum())) if np.isfinite(losses).sum() > 1 else 0.0,
            "complexity": 0.0,
            "spec": None,
        })

        for spec in self._candidate_specs(kind):
            pipe = self._make_pipeline(spec, kind)
            try:
                with threadpool_limits(limits=1):
                    fold_scores = np.asarray(cross_val_score(
                        pipe, X_cv, y_cv, cv=splitter, scoring=scoring,
                        n_jobs=self.n_jobs, error_score=np.nan, groups=groups_cv,
                    ), dtype=float)
                valid = np.isfinite(fold_scores)
                if not valid.any():
                    notes.append(f"Candidate {spec['name']} produced no valid folds and was skipped.")
                    continue
                fold_losses = -fold_scores[valid] if kind == "numeric" else 1.0 - fold_scores[valid]
                mean_loss = float(np.mean(fold_losses))
                se_loss = float(np.std(fold_losses, ddof=1) / np.sqrt(len(fold_losses))) if len(fold_losses) > 1 else 0.0
                results.append({
                    "name": spec["name"], "mean_loss": mean_loss,
                    "se_loss": se_loss, "complexity": float(spec["complexity"]), "spec": spec,
                })
                candidate_scores[spec["name"]] = fold_losses.tolist()
            except Exception as exc:
                notes.append(f"Candidate {spec['name']} skipped: {type(exc).__name__}: {exc}")

        if len(results) == 1:
            notes.append("No supervised candidate completed CV; baseline used.")
            return TargetModel(target, kind, None, baseline_name, [], {}, results[0]["mean_loss"], results[0]["se_loss"], len(y), fallback, notes, {baseline_name: results[0]["mean_loss"]}, label_encoder=encoder, class_value_map=class_value_map)

        best = min(results, key=lambda r: r["mean_loss"])
        if self.use_one_se_rule:
            threshold = best["mean_loss"] + best["se_loss"]
            eligible = [r for r in results if r["mean_loss"] <= threshold]
            chosen = min(eligible, key=lambda r: (r["complexity"], r["mean_loss"]))
            notes.append("Model selection used the one-standard-error rule to prefer a simpler model within the best model's CV uncertainty band.")
        else:
            chosen = best
            threshold = best["mean_loss"]
        notes.append(f"Best CV loss={best['mean_loss']:.6f}; chosen={chosen['name']}; threshold={threshold:.6f}.")
        candidate_losses = {r["name"]: float(r["mean_loss"]) for r in results}
        candidate_ses = {r["name"]: float(r["se_loss"]) for r in results}

        if chosen["spec"] is None:
            return TargetModel(
                target, kind, None, baseline_name, [], {}, chosen["mean_loss"], chosen["se_loss"],
                len(y), fallback, notes, candidate_losses, candidate_ses, encoder, class_value_map,
            )

        permutation_importance = self._cross_validated_permutation_importance(
            chosen["spec"], kind, X_cv, y_cv, splitter, groups_cv
        )
        final_model = self._make_pipeline(chosen["spec"], kind)
        with threadpool_limits(limits=1):
            final_model.fit(X_all, y)
        selector = final_model.named_steps["select"]
        chosen_features = sorted({self.source_map_.get(f, f) for f in selector.selected_features_})
        notes.append("All preprocessing and feature selection were fitted inside CV folds; final pipeline was then fitted on all observed target rows.")
        notes.append(f"Validation strategy: {self.cv_strategy}.")
        return TargetModel(
            target=target, kind=kind, model=final_model, algorithm=chosen["name"],
            features=chosen_features, feature_scores=dict(selector.feature_scores_),
            cv_loss=chosen["mean_loss"], cv_se=chosen["se_loss"], observed_count=len(y),
            fallback=fallback, notes=notes, candidate_losses=candidate_losses,
            candidate_standard_errors=candidate_ses, label_encoder=encoder, class_value_map=class_value_map,
            permutation_importance=permutation_importance,
        )

    def fit(self, X: pd.DataFrame) -> "AdaptiveTargetSpecificImputer":
        frame = self._prepare_input(X)
        self._validate_configuration(frame)
        self.columns_ = list(frame.columns)
        self.schema_ = self._infer_schema(frame)
        auto_ids = self._detect_ids(frame)
        # Explicit exclusions always win; keep_columns only overrides automatic name detection.
        self.excluded_detected_ = sorted(set(self.exclude_columns) | (auto_ids - set(self.keep_columns)))
        if self.target_columns is None:
            # Automatically select missing data columns, but never turn identifiers or
            # validation keys into imputation targets by accident.
            reserved = set(self.excluded_detected_)
            if self.group_column:
                reserved.add(self.group_column)
            if self.time_column:
                reserved.add(self.time_column)
            targets = [c for c in frame.columns if frame[c].isna().any() and c not in reserved]
        else:
            targets = [str(c) for c in self.target_columns]
        unknown = set(targets) - set(frame.columns)
        if unknown:
            raise ValueError(f"Target columns not found: {sorted(unknown)}")
        if set(targets) & set(self.excluded_detected_):
            raise ValueError(f"Identifier/excluded columns cannot be targets: {sorted(set(targets) & set(self.excluded_detected_))}")

        self.models_ = {}
        report_rows: list[dict[str, Any]] = []
        candidate_rows: list[dict[str, Any]] = []
        for target in targets:
            predictors = [c for c in frame.columns if c != target and c not in self.excluded_detected_
                          and c not in {self.group_column, self.time_column}]
            tm = self._fit_target(frame, target, predictors)
            self.models_[target] = tm
            report_rows.append({
                "target": target,
                "target_type": tm.kind,
                "missing_rate_fit": float(frame[target].isna().mean()),
                "observed_n": tm.observed_count,
                "selected_algorithm": tm.algorithm,
                "selected_features": ", ".join(tm.features),
                "feature_scores": repr(tm.feature_scores),
                "permutation_importance": repr(tm.permutation_importance),
                "cv_loss": tm.cv_loss,
                "cv_standard_error": tm.cv_se,
                "candidate_losses": repr(tm.candidate_losses),
                "notes": " | ".join(tm.notes),
            })
            for algorithm, loss in tm.candidate_losses.items():
                candidate_rows.append({
                    "target": target, "algorithm": algorithm,
                    "cv_loss": loss,
                    "cv_standard_error": tm.candidate_standard_errors.get(algorithm),
                    "selected": algorithm == tm.algorithm,
                })
        self.report_ = pd.DataFrame(report_rows)
        self.candidate_report_ = pd.DataFrame(candidate_rows)
        self._fitted = True
        return self

    def transform(self, X: pd.DataFrame, return_diagnostics: bool = False):
        if not self._fitted:
            raise RuntimeError("Call fit() before transform().")
        cleaned = self._prepare_input(X)
        missing_columns = set(self.columns_) - set(cleaned.columns)
        if missing_columns:
            raise ValueError(f"Input is missing columns used during fit: {sorted(missing_columns)}")
        frame = cleaned.loc[:, self.columns_].copy()
        out = cleaned.copy()  # Preserve extra columns supplied at transform time.
        diagnostic_rows: list[dict[str, Any]] = []

        for target, tm in self.models_.items():
            positions = np.flatnonzero(frame[target].isna().to_numpy())
            if len(positions) == 0:
                continue
            col_position = out.columns.get_loc(target)
            method = tm.algorithm
            if tm.model is None:
                if pd.isna(tm.fallback):
                    method = "not_imputable"
                    for row_pos in positions:
                        diagnostic_rows.append({
                            "row_position": int(row_pos), "row_index": frame.index[row_pos],
                            "target": target, "method": method, "prediction": np.nan,
                            "cv_loss": tm.cv_loss, "cv_standard_error": tm.cv_se,
                            "selected_features": ", ".join(tm.features),
                            "uncertainty_note": "No observed target values exist; no estimate was produced.",
                        })
                    continue
                predictions = np.repeat(tm.fallback, len(positions))
                method = f"{method}_fallback"
            else:
                predictors = [c for c in self.columns_ if c != target and c not in self.excluded_detected_
                              and c not in {self.group_column, self.time_column}]
                X_missing = self._make_feature_frame(frame.iloc[positions], predictors)
                # _make_feature_frame refreshes source maps; fit-time mapping is deterministic.
                try:
                    raw_pred = tm.model.predict(X_missing)
                    if tm.kind == "categorical":
                        decoded = tm.label_encoder.inverse_transform(np.asarray(raw_pred, dtype=int))
                        predictions = np.asarray([tm.class_value_map[token] for token in decoded], dtype=object)
                    else:
                        predictions = np.asarray(raw_pred, dtype=float)
                except Exception as exc:
                    if pd.isna(tm.fallback):
                        method = "not_imputable"
                        continue
                    predictions = np.repeat(tm.fallback, len(positions))
                    method = "fallback_after_prediction_error"
                    warnings.warn(f"Prediction failed for target {target!r}; fallback used: {exc}")

            if tm.kind == "categorical":
                out[target] = out[target].astype(object)
            else:
                # Predictions may be fractional even when the observed input happened
                # to be integer-typed. Promote explicitly to avoid truncation/coercion.
                out[target] = pd.to_numeric(out[target], errors="coerce").astype(float)
            out.iloc[positions, col_position] = predictions
            for j, row_pos in enumerate(positions):
                diagnostic_rows.append({
                    "row_position": int(row_pos),
                    "row_index": frame.index[row_pos],
                    "target": target,
                    "method": method,
                    "prediction": predictions[j],
                    "cv_loss": tm.cv_loss,
                    "cv_standard_error": tm.cv_se,
                    "selected_features": ", ".join(tm.features),
                    "uncertainty_note": "CV loss is a global model-selection estimate, not an individual calibrated confidence interval.",
                })
        diagnostics = pd.DataFrame(diagnostic_rows)
        if return_diagnostics:
            return out, diagnostics
        return out

    def fit_transform(self, X: pd.DataFrame, return_diagnostics: bool = False):
        return self.fit(X).transform(X, return_diagnostics=return_diagnostics)

    def save_report(self, path: str | Path) -> None:
        if self.report_ is None:
            raise RuntimeError("Call fit() before saving the report.")
        self.report_.to_csv(path, index=False)

    def save(self, path: str | Path) -> None:
        if not self._fitted:
            raise RuntimeError("Call fit() before saving the fitted ATSI object.")
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: str | Path) -> "AdaptiveTargetSpecificImputer":
        obj = joblib.load(path)
        if not isinstance(obj, cls):
            raise TypeError("The file does not contain a compatible ATSI imputer.")
        return obj

    def feature_ranking(self, target: str) -> pd.DataFrame:
        if target not in self.models_:
            raise KeyError(f"Unknown or unfitted target: {target}")
        tm = self.models_[target]
        features = set(tm.feature_scores) | set(tm.permutation_importance)
        rows = []
        for feature in features:
            importance = tm.permutation_importance.get(feature, {})
            rows.append({
                "feature": feature,
                "mutual_information": tm.feature_scores.get(feature, np.nan),
                "permutation_loss_increase": importance.get("mean_loss_increase", np.nan),
                "permutation_std": importance.get("std_loss_increase", np.nan),
                "fold_selection_frequency": importance.get("fold_selection_frequency", np.nan),
                "n_permutations": importance.get("n_permutations", 0.0),
            })
        if not rows:
            return pd.DataFrame(columns=[
                "feature", "mutual_information", "permutation_loss_increase",
                "permutation_std", "fold_selection_frequency", "n_permutations",
            ])
        return pd.DataFrame(rows).sort_values(
            ["permutation_loss_increase", "mutual_information"],
            ascending=[False, False], na_position="last", ignore_index=True,
        )


def evaluate_missing_cells(y_true: pd.Series, y_pred: pd.Series, kind: str) -> dict[str, float]:
    """Metrics computed only on values intentionally hidden in an untouched test set."""
    if kind == "numeric":
        from sklearn.metrics import mean_squared_error
        yt = pd.to_numeric(y_true, errors="coerce").to_numpy(dtype=float)
        yp = pd.to_numeric(y_pred, errors="coerce").to_numpy(dtype=float)
        return {
            "mae": float(mean_absolute_error(yt, yp)),
            "rmse": float(np.sqrt(mean_squared_error(yt, yp))),
        }
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }
