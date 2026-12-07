"""Scikit-learn–compatible estimators backed by Thulean's Tabular Foundation Model API.

Zero ``scikit-learn`` runtime dependency required, while implementing the standard
estimator protocol (``fit``, ``predict``, ``predict_proba``, ``score``, ``get_params``,
``set_params``, ``classes_``, ``n_features_in_``, ``feature_names_in_``) so estimators
drop straight into ``sklearn.pipeline.Pipeline`` and ``cross_val_score``.
"""

from __future__ import annotations

import pathlib
import pickle
from collections.abc import Sequence
from typing import Any, TypeVar

import numpy as np
import pyarrow as pa
import pyarrow.ipc as paipc

from .client import ContextHandle, Prediction, PresetType, TaskType, ThuleanClient
from .codec import encode_arrow_stream, to_arrow_table
from .errors import APIError, NotFittedError, TableError

_TEst = TypeVar("_TEst", bound="_BaseThuleanEstimator")


def _target_to_arrow_array(y: Any) -> pa.Array:
    """Convert a 1D target sequence (ndarray, Series, pyarrow Array, list) to a ``pa.Array``."""
    if isinstance(y, pa.ChunkedArray):
        return y.combine_chunks()
    if isinstance(y, pa.Array):
        return y
    if hasattr(y, "to_arrow"):
        arr = y.to_arrow()
        if isinstance(arr, pa.ChunkedArray):
            return arr.combine_chunks()
        if isinstance(arr, pa.Array):
            return arr
    if hasattr(y, "to_numpy"):
        arr_np = np.asarray(y.to_numpy())
    else:
        arr_np = np.asarray(y)

    if arr_np.ndim == 2 and arr_np.shape[1] == 1:
        arr_np = arr_np.ravel()
    if arr_np.ndim != 1:
        raise TableError(f"Target y must be 1D, got shape {arr_np.shape}")

    if arr_np.dtype.kind in {"i", "u"}:
        return pa.array(np.asarray(arr_np, dtype=np.int64))
    if arr_np.dtype.kind == "f":
        return pa.array(np.asarray(arr_np, dtype=np.float32))
    if arr_np.dtype.kind in {"b", "U", "S", "O"}:
        return pa.array(arr_np.tolist())
    raise TableError(f"Unsupported target dtype {arr_np.dtype}")


def _choose_target_column_name(feature_names: Sequence[str]) -> str:
    existing = set(feature_names)
    candidate = "__thulean_target__"
    idx = 1
    while candidate in existing:
        candidate = f"__thulean_target_{idx}__"
        idx += 1
    return candidate


def _combine_features_and_target(X: Any, y: Any) -> tuple[pa.Table, str, tuple[str, ...]]:
    x_table = to_arrow_table(X)
    y_array = _target_to_arrow_array(y)
    if len(y_array) != x_table.num_rows:
        raise TableError(
            f"X and y have inconsistent numbers of samples: {x_table.num_rows} vs {len(y_array)}"
        )
    feature_names = tuple(x_table.column_names)
    target_col = _choose_target_column_name(feature_names)
    support_table = x_table.append_column(target_col, y_array)
    return support_table, target_col, feature_names


class _BaseThuleanEstimator:
    """Shared base class for ``ThuleanClassifier`` and ``ThuleanRegressor``."""

    _task: TaskType

    def __init__(
        self,
        *,
        preset: PresetType | None = "balanced",
        members: int | None = None,
        seed: int = 42,
        cache_context: bool = True,
        ttl_seconds: float | None = None,
        context_id: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float = 120.0,
        client: ThuleanClient | None = None,
    ) -> None:
        self.preset = preset
        self.members = members
        self.seed = seed
        self.cache_context = cache_context
        self.ttl_seconds = ttl_seconds
        self.context_id = context_id
        self.api_key = api_key
        self.base_url = base_url
        self.timeout = timeout
        self.client = client

        self._owned_client: ThuleanClient | None = None
        self._context: ContextHandle | None = None
        self._support_table: pa.Table | None = None
        self._target_col: str | None = None
        self.last_prediction_: Prediction | None = None

    def _get_client(self) -> ThuleanClient:
        if self.client is not None:
            return self.client
        if self._owned_client is None:
            self._owned_client = ThuleanClient(
                api_key=self.api_key,
                base_url=self.base_url,
                timeout=self.timeout,
            )
        return self._owned_client

    def close(self, *, delete_context: bool = False) -> None:
        """Close the internal HTTP client (and optionally delete the cached server context)."""
        if delete_context and self._context is not None:
            try:
                self._context.delete()
            finally:
                self._context = None
        if self._owned_client is not None:
            self._owned_client.close()
            self._owned_client = None

    def delete_context(self) -> bool:
        """Delete the server-side cached context created by ``fit``, if any."""
        if self._context is None:
            return False
        deleted = self._context.delete()
        self._context = None
        self.context_id_ = None
        return deleted

    def __enter__(self) -> _BaseThuleanEstimator:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        """Get estimator hyperparameters (scikit-learn compatible)."""
        del deep
        return {
            "preset": self.preset,
            "members": self.members,
            "seed": self.seed,
            "cache_context": self.cache_context,
            "ttl_seconds": self.ttl_seconds,
            "context_id": self.context_id,
            "api_key": self.api_key,
            "base_url": self.base_url,
            "timeout": self.timeout,
            "client": self.client,
        }

    def set_params(self, **params: Any) -> _BaseThuleanEstimator:
        """Set estimator hyperparameters (scikit-learn compatible)."""
        valid = self.get_params(deep=False)
        for key, value in params.items():
            if key not in valid:
                raise ValueError(
                    f"Invalid parameter {key!r} for estimator {type(self).__name__}."
                )
            setattr(self, key, value)
        return self

    def __sklearn_clone__(self) -> _BaseThuleanEstimator:
        """Support ``sklearn.base.clone`` / ``cross_val_score`` without deepcopying httpx locks."""
        return type(self)(**self.get_params(deep=False))

    def __sklearn_is_fitted__(self) -> bool:
        """Support ``sklearn.utils.validation.check_is_fitted``."""
        return (
            self._context is not None
            or self._support_table is not None
            or bool(getattr(self, "context_id_", None))
        )

    def __sklearn_tags__(self) -> Any:
        """Support scikit-learn >= 1.6 estimator tags without requiring scikit-learn at install time."""
        from sklearn.utils._tags import (
            ClassifierTags,
            InputTags,
            RegressorTags,
            Tags,
            TargetTags,
        )

        is_clf = self._task == "classification"
        return Tags(
            estimator_type="classifier" if is_clf else "regressor",
            target_tags=TargetTags(required=True),
            input_tags=InputTags(
                two_d_array=True,
                categorical=True,
                string=True,
                allow_nan=True,
            ),
            classifier_tags=ClassifierTags() if is_clf else None,
            regressor_tags=RegressorTags() if not is_clf else None,
        )

    def _check_is_fitted(self) -> None:
        if (
            self._context is None
            and self._support_table is None
            and not getattr(self, "context_id_", None)
        ):
            raise NotFittedError(
                f"This {type(self).__name__} instance is not fitted yet. "
                "Call 'fit(X, y)' before calling predict."
            )

    def _resolved_ttl(self) -> float:
        if self.ttl_seconds is not None:
            return float(self.ttl_seconds)
        # Named models default to 7-day server persistence; anonymous fits default to 1 hour.
        return float(7 * 86400) if self.context_id is not None else 3600.0

    @classmethod
    def from_context(
        cls: type[_TEst],
        context_id: str,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float = 120.0,
        client: ThuleanClient | None = None,
    ) -> _TEst:
        """Reconnect to a previously fitted server-side context by ``context_id`` without re-fitting."""
        est = cls(
            context_id=context_id,
            api_key=api_key,
            base_url=base_url,
            timeout=timeout,
            client=client,
        )
        handle = est._get_client().get_context(context_id)
        if handle.task != cls._task:
            est.close()
            raise ValueError(
                f"Context {context_id!r} has task={handle.task!r}, "
                f"expected {cls._task!r} for {cls.__name__}."
            )
        meta = handle.metadata
        est._context = handle
        est.context_id_ = handle.context_id
        if meta.get("preset") is not None:
            est.preset = meta["preset"]
        if meta.get("members") is not None:
            est.members = int(meta["members"])
        feature_names = meta.get("feature_names") or []
        if feature_names:
            est.feature_names_in_ = np.asarray(feature_names, dtype=object)
            est.n_features_in_ = len(feature_names)
        if cls._task == "classification" and meta.get("classes") is not None:
            est.classes_ = np.asarray(meta["classes"])  # type: ignore[attr-defined]
        return est

    def __getstate__(self) -> dict[str, Any]:
        """Serialize estimator for ``pickle`` / ``joblib`` without leaking API keys or HTTP locks."""
        state = self.__dict__.copy()
        state["api_key"] = None
        state["client"] = None
        state["_owned_client"] = None
        state["last_prediction_"] = None
        if self._context is not None:
            state["_context_metadata"] = dict(self._context.metadata)
        else:
            state["_context_metadata"] = None
        state["_context"] = None
        if self._support_table is not None:
            state["_support_arrow_bytes"] = encode_arrow_stream(self._support_table)
        else:
            state["_support_arrow_bytes"] = None
        state["_support_table"] = None
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        arrow_bytes = state.pop("_support_arrow_bytes", None)
        ctx_meta = state.pop("_context_metadata", None)
        self.__dict__.update(state)
        self._owned_client = None
        self._context = None
        self._restored_context_meta = ctx_meta
        if arrow_bytes is not None:
            self._support_table = paipc.open_stream(pa.py_buffer(arrow_bytes)).read_all()
        else:
            self._support_table = None

    def save(self, path: str | pathlib.Path) -> pathlib.Path:
        """Save this fitted estimator to disk (never writes your API key)."""
        self._check_is_fitted()
        dest = pathlib.Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("wb") as fh:
            pickle.dump(self, fh)
        return dest

    @classmethod
    def load(
        cls: type[_TEst],
        path: str | pathlib.Path,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        client: ThuleanClient | None = None,
    ) -> _TEst:
        """Load an estimator saved with ``.save()`` and bind credentials from env or arguments.

        Security note: uses ``pickle.load`` (standard for scikit-learn estimators). Only load
        files created by your own trusted environment.
        """
        with pathlib.Path(path).open("rb") as fh:
            obj = pickle.load(fh)
        if not isinstance(obj, cls):
            raise TypeError(f"Expected {cls.__name__} in {path}, got {type(obj).__name__}")
        if api_key is not None:
            obj.api_key = api_key
        if base_url is not None:
            obj.base_url = base_url
        if client is not None:
            obj.client = client
        return obj

    def _prepare_query(self, X: Any) -> pa.Table:
        feature_names: tuple[str, ...] | None = None
        if hasattr(self, "feature_names_in_"):
            feature_names = tuple(str(c) for c in self.feature_names_in_)
        if isinstance(X, np.ndarray):
            table = to_arrow_table(X, columns=feature_names)
        else:
            table = to_arrow_table(X)
        if hasattr(self, "n_features_in_") and table.num_columns != self.n_features_in_:
            raise TableError(
                f"X has {table.num_columns} features, but {type(self).__name__} "
                f"is expecting {self.n_features_in_} features as input."
            )
        return table

    def _fit_common(self, X: Any, y: Any) -> pa.Table:
        support_table, target_col, feature_names = _combine_features_and_target(X, y)
        self.n_features_in_ = len(feature_names)
        self.feature_names_in_ = np.asarray(feature_names, dtype=object)
        self._target_col = target_col
        self._context = None
        self._support_table = None
        self.context_id_: str | None = None

        if self.cache_context:
            ctx = self._get_client().create_context(
                support_table,
                target=target_col,
                task=self._task,
                members=self.members,
                preset=self.preset if self.members is None else None,
                seed=self.seed,
                context_id=self.context_id,
                ttl_seconds=self._resolved_ttl(),
                overwrite=self.context_id is not None,
            )
            self._context = ctx
            self.context_id_ = ctx.context_id
        else:
            self._support_table = support_table

        return support_table

    def _ensure_context_handle(self) -> ContextHandle | None:
        if self._context is not None:
            return self._context
        cid = getattr(self, "context_id_", None)
        if not cid:
            return None
        meta = getattr(self, "_restored_context_meta", None)
        if isinstance(meta, dict) and meta.get("context_id") == cid:
            self._context = ContextHandle(self._get_client(), meta)
        else:
            self._context = self._get_client().get_context(cid)
        return self._context

    def _run_predict(self, X: Any, *, return_probabilities: bool) -> Prediction:
        self._check_is_fitted()
        query_table = self._prepare_query(X)

        ctx = self._ensure_context_handle()
        if ctx is not None:
            try:
                pred = ctx.predict(
                    query_table,
                    return_probabilities=return_probabilities,
                )
            except APIError as exc:
                if exc.status_code == 404 and self._support_table is not None and self._target_col:
                    # Server context expired after load(); transparently re-fit from saved table.
                    new_ctx = self._get_client().create_context(
                        self._support_table,
                        target=self._target_col,
                        task=self._task,
                        members=self.members,
                        preset=self.preset if self.members is None else None,
                        seed=self.seed,
                        context_id=self.context_id,
                        ttl_seconds=self._resolved_ttl(),
                        overwrite=True,
                    )
                    self._context = new_ctx
                    self.context_id_ = new_ctx.context_id
                    pred = new_ctx.predict(
                        query_table,
                        return_probabilities=return_probabilities,
                    )
                else:
                    raise
        else:
            assert self._support_table is not None and self._target_col is not None
            pred = self._get_client().predict(
                self._support_table,
                query_table,
                target=self._target_col,
                task=self._task,
                members=self.members,
                preset=self.preset if self.members is None else None,
                seed=self.seed,
                return_probabilities=return_probabilities,
            )
        self.last_prediction_ = pred
        return pred

    def __repr__(self) -> str:
        parts = [f"preset={self.preset!r}"]
        if self.members is not None:
            parts.append(f"members={self.members!r}")
        if not self.cache_context:
            parts.append("cache_context=False")
        return f"{type(self).__name__}({', '.join(parts)})"


class ThuleanClassifier(_BaseThuleanEstimator):
    """Scikit-learn–style tabular classifier powered by Thulean's Tabular Foundation Model.

    Example
    -------
    >>> from thulean import ThuleanClassifier
    >>> clf = ThuleanClassifier()
    >>> clf.fit(X_train, y_train)
    >>> preds = clf.predict(X_test)
    >>> probs = clf.predict_proba(X_test)
    """

    _estimator_type = "classifier"
    _task: TaskType = "classification"

    def fit(self, X: Any, y: Any) -> ThuleanClassifier:
        """Fit the classifier on labeled training data ``(X, y)``."""
        support_table = self._fit_common(X, y)
        if self._context is not None and self._context.metadata.get("classes") is not None:
            self.classes_ = np.asarray(self._context.metadata["classes"])
        else:
            assert self._target_col is not None
            y_vals = support_table.column(self._target_col).to_pylist()
            non_null = [v for v in y_vals if v is not None]
            try:
                unique_classes = sorted(set(non_null))
            except TypeError:
                unique_classes = list(dict.fromkeys(non_null))
            self.classes_ = np.asarray(unique_classes)
        return self

    def predict(self, X: Any) -> np.ndarray:
        """Predict class labels for samples in ``X``."""
        pred = self._run_predict(X, return_probabilities=False)
        if pred.classes is not None:
            self.classes_ = np.asarray(pred.classes)
        return np.asarray(pred.predictions)

    def predict_proba(self, X: Any) -> np.ndarray:
        """Predict class probabilities for samples in ``X`` aligned with ``self.classes_``."""
        pred = self._run_predict(X, return_probabilities=True)
        if pred.classes is not None:
            self.classes_ = np.asarray(pred.classes)
        if pred.probabilities is None:
            raise RuntimeError("Server response did not include class probabilities")
        return pred.probabilities

    def score(self, X: Any, y: Any) -> float:
        """Return mean classification accuracy on ``(X, y)``."""
        y_true = np.asarray(y)
        y_pred = self.predict(X)
        if len(y_true) != len(y_pred):
            raise TableError(f"X and y have inconsistent lengths: {len(y_pred)} vs {len(y_true)}")
        return float(np.mean(y_pred == y_true))


class ThuleanRegressor(_BaseThuleanEstimator):
    """Scikit-learn–style tabular regressor powered by Thulean's Tabular Foundation Model.

    Example
    -------
    >>> from thulean import ThuleanRegressor
    >>> reg = ThuleanRegressor()
    >>> reg.fit(X_train, y_train)
    >>> preds = reg.predict(X_test)
    """

    _estimator_type = "regressor"
    _task: TaskType = "regression"

    def fit(self, X: Any, y: Any) -> ThuleanRegressor:
        """Fit the regressor on labeled training data ``(X, y)``."""
        self._fit_common(X, y)
        return self

    def predict(self, X: Any) -> np.ndarray:
        """Predict continuous target values for samples in ``X``."""
        pred = self._run_predict(X, return_probabilities=False)
        return np.asarray(pred.predictions, dtype=np.float32)

    def score(self, X: Any, y: Any) -> float:
        """Return the coefficient of determination ($R^2$) on ``(X, y)``."""
        y_true = np.asarray(y, dtype=np.float64)
        y_pred = np.asarray(self.predict(X), dtype=np.float64)
        if len(y_true) != len(y_pred):
            raise TableError(f"X and y have inconsistent lengths: {len(y_pred)} vs {len(y_true)}")
        ss_res = float(np.sum((y_true - y_pred) ** 2))
        ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
        if ss_tot == 0.0:
            return 1.0 if ss_res == 0.0 else 0.0
        return 1.0 - (ss_res / ss_tot)
