"""Tests for scikit-learn–style ThuleanClassifier and ThuleanRegressor."""

from __future__ import annotations

import httpx
import numpy as np
import orjson
import pyarrow as pa
import pyarrow.ipc as paipc
import pytest

from thulean import (
    NotFittedError,
    TableError,
    ThuleanClassifier,
    ThuleanClient,
    ThuleanRegressor,
)
from thulean.codec import ARROW_CLASSES_META_KEY, ARROW_STREAM_MIME, encode_arrow_stream


def _arrow_pred_bytes(
    *,
    task: str,
    predictions: list,
    probabilities: list[list[float]] | None = None,
    classes: list | None = None,
) -> bytes:
    cols: dict[str, pa.Array] = {}
    meta: dict[bytes, bytes] = {}
    if task == "regression":
        cols["prediction"] = pa.array(np.asarray(predictions, dtype=np.float32))
    else:
        cols["prediction"] = pa.array(predictions)
        if classes is not None:
            meta[ARROW_CLASSES_META_KEY] = orjson.dumps(classes)
        if probabilities is not None and classes is not None:
            arr = np.asarray(probabilities, dtype=np.float32)
            for idx, cls in enumerate(classes):
                cols[f"prob_{cls}"] = pa.array(arr[:, idx])
    table = pa.table(cols)
    if meta:
        table = table.replace_schema_metadata(meta)
    return encode_arrow_stream(table)


def test_classifier_fit_predict_proba_score_cached() -> None:
    calls: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append((request.method, request.url.path))
        if request.method == "POST" and request.url.path == "/v1/contexts":
            tbl = paipc.open_stream(pa.py_buffer(request.content)).read_all()
            assert tbl.num_rows == 4
            assert "__thulean_target__" in tbl.column_names
            return httpx.Response(
                200,
                json={
                    "context_id": "ctx-clf",
                    "task": "classification",
                    "classes": ["no", "yes"],
                },
            )
        if request.method == "POST" and request.url.path == "/v1/contexts/ctx-clf/predict":
            want_proba = request.url.params.get("return_probabilities") == "true"
            payload = _arrow_pred_bytes(
                task="classification",
                predictions=["no", "yes"],
                probabilities=[[0.85, 0.15], [0.1, 0.9]] if want_proba else None,
                classes=["no", "yes"],
            )
            return httpx.Response(
                200,
                content=payload,
                headers={
                    "Content-Type": ARROW_STREAM_MIME,
                    "X-Thulean-Cache-Hit": "true",
                    "X-Thulean-Context-Id": "ctx-clf",
                },
            )
        if request.method == "DELETE" and request.url.path == "/v1/contexts/ctx-clf":
            return httpx.Response(200, json={"deleted": True})
        return httpx.Response(404)

    X_train = np.array([[0.1, 1.0], [0.2, 1.1], [0.8, 5.0], [0.9, 5.1]], dtype=np.float32)
    y_train = np.array(["no", "no", "yes", "yes"])
    X_test = np.array([[0.15, 1.05], [0.85, 5.05]], dtype=np.float32)
    y_test = np.array(["no", "yes"])

    client = ThuleanClient(api_key="thu_test", transport=httpx.MockTransport(handler))
    clf = ThuleanClassifier(preset="fast", client=client)

    with pytest.raises(NotFittedError):
        clf.predict(X_test)

    assert clf.fit(X_train, y_train) is clf
    assert clf.n_features_in_ == 2
    assert clf.feature_names_in_.tolist() == ["f0", "f1"]
    assert clf.classes_.tolist() == ["no", "yes"]
    assert clf.context_id_ == "ctx-clf"

    preds = clf.predict(X_test)
    assert isinstance(preds, np.ndarray)
    assert preds.tolist() == ["no", "yes"]

    probs = clf.predict_proba(X_test)
    assert probs.shape == (2, 2)
    assert probs[0, 0] == pytest.approx(0.85)
    assert probs[1, 1] == pytest.approx(0.9)

    assert clf.score(X_test, y_test) == pytest.approx(1.0)
    assert clf.delete_context() is True
    assert ("POST", "/v1/contexts") in calls
    assert ("DELETE", "/v1/contexts/ctx-clf") in calls


def test_classifier_stateless_zero_retention_mode() -> None:
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        assert request.url.path == "/v1/predict"
        payload = _arrow_pred_bytes(
            task="classification",
            predictions=[0, 1],
            probabilities=[[0.9, 0.1], [0.2, 0.8]],
            classes=[0, 1],
        )
        return httpx.Response(200, content=payload, headers={"Content-Type": ARROW_STREAM_MIME})

    client = ThuleanClient(api_key="thu_test", transport=httpx.MockTransport(handler))
    clf = ThuleanClassifier(cache_context=False, client=client)
    clf.fit({"a": [1, 2, 3, 4], "b": [10, 20, 30, 40]}, [0, 0, 1, 1])

    # Fit in stateless mode makes zero network requests
    assert calls == []
    assert clf.context_id_ is None
    assert clf.classes_.tolist() == [0, 1]

    preds = clf.predict({"a": [1.5, 3.5], "b": [15, 35]})
    assert preds.tolist() == [0, 1]
    assert calls == ["/v1/predict"]


def test_regressor_fit_predict_and_r2_score() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/contexts":
            return httpx.Response(200, json={"context_id": "ctx-reg", "task": "regression"})
        if request.url.path == "/v1/contexts/ctx-reg/predict":
            payload = _arrow_pred_bytes(task="regression", predictions=[10.0, 20.0, 30.0])
            return httpx.Response(200, content=payload, headers={"Content-Type": ARROW_STREAM_MIME})
        return httpx.Response(404)

    client = ThuleanClient(api_key="thu_test", transport=httpx.MockTransport(handler))
    reg = ThuleanRegressor(client=client)
    reg.fit({"x": [1.0, 2.0, 3.0, 4.0]}, [10.0, 20.0, 30.0, 40.0])
    preds = reg.predict({"x": [1.0, 2.0, 3.0]})
    assert preds.dtype == np.float32
    assert preds.tolist() == pytest.approx([10.0, 20.0, 30.0])
    assert reg.score({"x": [1.0, 2.0, 3.0]}, [10.0, 20.0, 30.0]) == pytest.approx(1.0)


def test_validation_and_sklearn_params_protocol() -> None:
    clf = ThuleanClassifier(preset="fast", seed=7)
    params = clf.get_params()
    assert params["preset"] == "fast" and params["seed"] == 7
    clf.set_params(preset="best", members=16)
    assert clf.preset == "best" and clf.members == 16

    with pytest.raises(ValueError):
        clf.set_params(nonexistent_param=123)

    with pytest.raises(TableError):
        clf.fit({"a": [1, 2, 3]}, [0, 1])  # mismatched length


def test_sklearn_pipeline_and_clone_compatibility() -> None:
    sklearn = pytest.importorskip("sklearn")
    from sklearn.base import clone
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/contexts":
            return httpx.Response(
                200,
                json={"context_id": "ctx-pipe", "task": "classification", "classes": [0, 1]},
            )
        if request.url.path == "/v1/contexts/ctx-pipe/predict":
            payload = _arrow_pred_bytes(
                task="classification",
                predictions=[0, 1],
                probabilities=[[0.95, 0.05], [0.05, 0.95]],
                classes=[0, 1],
            )
            return httpx.Response(200, content=payload, headers={"Content-Type": ARROW_STREAM_MIME})
        return httpx.Response(404)

    assert sklearn is not None
    client = ThuleanClient(api_key="thu_test", transport=httpx.MockTransport(handler))
    pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", ThuleanClassifier(preset="fast", client=client)),
        ]
    )
    cloned = clone(pipe)
    X_train = np.array([[0.0, 1.0], [0.1, 1.1], [5.0, 6.0], [5.1, 6.1]])
    y_train = np.array([0, 0, 1, 1])
    X_test = np.array([[0.05, 1.05], [5.05, 6.05]])

    cloned.fit(X_train, y_train)
    assert cloned.predict(X_test).tolist() == [0, 1]
    assert cloned.predict_proba(X_test).shape == (2, 2)


def test_from_context_and_save_load_reuse(tmp_path) -> None:
    import pickle

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path == "/v1/contexts":
            return httpx.Response(
                201,
                json={
                    "context_id": "churn-v1",
                    "task": "classification",
                    "preset": "balanced",
                    "members": 8,
                    "feature_names": ["age", "income"],
                    "classes": ["no", "yes"],
                },
            )
        if request.method == "GET" and request.url.path == "/v1/contexts/churn-v1":
            return httpx.Response(
                200,
                json={
                    "context_id": "churn-v1",
                    "task": "classification",
                    "preset": "balanced",
                    "members": 8,
                    "feature_names": ["age", "income"],
                    "classes": ["no", "yes"],
                },
            )
        if request.method == "POST" and request.url.path == "/v1/contexts/churn-v1/predict":
            payload = _arrow_pred_bytes(
                task="classification",
                predictions=["no", "yes"],
                probabilities=[[0.88, 0.12], [0.15, 0.85]],
                classes=["no", "yes"],
            )
            return httpx.Response(
                200,
                content=payload,
                headers={"Content-Type": ARROW_STREAM_MIME, "X-Thulean-Cache-Hit": "true"},
            )
        return httpx.Response(404)

    secret_key = "thu_live_super_secret_do_not_serialize"
    client = ThuleanClient(api_key=secret_key, transport=httpx.MockTransport(handler))

    # 1. Fit named model
    clf = ThuleanClassifier(context_id="churn-v1", api_key=secret_key, client=client)
    clf.fit({"age": [25, 45, 30, 50], "income": [30000, 90000, 40000, 110000]}, ["no", "yes", "no", "yes"])

    # 2. Reconnect from a brand-new script using from_context()
    reconnected = ThuleanClassifier.from_context("churn-v1", client=client)
    assert reconnected.context_id_ == "churn-v1"
    assert reconnected.classes_.tolist() == ["no", "yes"]
    assert reconnected.n_features_in_ == 2
    assert reconnected.predict({"age": [26, 48], "income": [32000, 95000]}).tolist() == ["no", "yes"]

    # 3. Save/load & pickle never leak API key and reuse cached context
    model_path = tmp_path / "churn.thulean"
    clf.save(model_path)
    raw_bytes = model_path.read_bytes()
    assert secret_key.encode("utf-8") not in raw_bytes

    loaded = ThuleanClassifier.load(model_path, client=client)
    assert loaded.context_id_ == "churn-v1"
    assert loaded.predict_proba({"age": [26, 48], "income": [32000, 95000]}).shape == (2, 2)

    # Also works via raw pickle.dumps/loads (same protocol joblib uses)
    unpickled = pickle.loads(pickle.dumps(clf))
    unpickled.client = client
    assert unpickled.predict({"age": [26, 48], "income": [32000, 95000]}).tolist() == ["no", "yes"]
