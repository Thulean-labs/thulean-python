"""Unit tests for the standalone thulean Python SDK."""

from __future__ import annotations

import httpx
import numpy as np
import orjson
import pyarrow as pa
import pyarrow.ipc as paipc
import pytest

from thulean import (
    DEFAULT_BASE_URL,
    APIError,
    AuthenticationError,
    RateLimitError,
    TableError,
    ThuleanClient,
)
from thulean.codec import (
    ARROW_CLASSES_META_KEY,
    ARROW_STREAM_MIME,
    encode_arrow_stream,
    to_arrow_table,
)


def _mock_arrow_prediction_bytes(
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


def test_to_arrow_table_accepts_common_formats() -> None:
    # Column mapping
    t1 = to_arrow_table({"a": [1, 2], "b": ["x", "y"]})
    assert t1.num_rows == 2 and t1.column_names == ["a", "b"]

    # List of row dicts
    t2 = to_arrow_table([{"a": 1, "b": "x"}, {"a": 2, "b": "y"}])
    assert t2.num_rows == 2 and t2.column_names == ["a", "b"]

    # 2D numpy array
    t3 = to_arrow_table(np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32))
    assert t3.num_rows == 2 and t3.column_names == ["f0", "f1"]

    # Nested columns dict
    t4 = to_arrow_table({"columns": {"x": [10, 20]}})
    assert t4.num_rows == 2 and t4.column_names == ["x"]

    # PyArrow Table passthrough
    t5 = to_arrow_table(t1)
    assert t5 is t1

    # Mismatched lengths raise TableError
    with pytest.raises(TableError):
        to_arrow_table({"a": [1, 2], "b": [1]})


def test_client_defaults_and_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("THULEAN_API_KEY", "thu_live_env_test")
    monkeypatch.delenv("THULEAN_API_URL", raising=False)

    captured: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["auth"] = request.headers.get("authorization", "")
        captured["url"] = str(request.url)
        return httpx.Response(200, json={"status": "ok"})

    with ThuleanClient(transport=httpx.MockTransport(handler)) as client:
        assert client.base_url == DEFAULT_BASE_URL
        assert client.health() == {"status": "ok"}

    assert captured["auth"] == "Bearer thu_live_env_test"
    assert captured["url"] == f"{DEFAULT_BASE_URL}/healthz"


def test_one_shot_predict_and_context_roundtrip() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path == "/v1/predict":
            assert request.headers.get("accept") == ARROW_STREAM_MIME
            payload = _mock_arrow_prediction_bytes(
                task="classification",
                predictions=["no", "yes"],
                probabilities=[[0.9, 0.1], [0.2, 0.8]],
                classes=["no", "yes"],
            )
            return httpx.Response(
                200,
                content=payload,
                headers={
                    "Content-Type": ARROW_STREAM_MIME,
                    "X-Thulean-Predict-Ms": "12.5",
                    "X-Thulean-Fit-Ms": "4.2",
                    "X-Thulean-Cache-Hit": "false",
                    "X-Thulean-Batch-Size": "2",
                },
            )
        if request.method == "POST" and request.url.path == "/v1/contexts":
            assert request.headers.get("content-type") == ARROW_STREAM_MIME
            # Verify valid Arrow IPC stream was sent
            tbl = paipc.open_stream(pa.py_buffer(request.content)).read_all()
            assert tbl.num_rows == 4
            return httpx.Response(
                200,
                json={"context_id": "ctx-demo", "task": "regression", "n_support": 4},
            )
        if request.method == "POST" and request.url.path == "/v1/contexts/ctx-demo/predict":
            payload = _mock_arrow_prediction_bytes(
                task="regression",
                predictions=[10.5, 20.25],
            )
            return httpx.Response(
                200,
                content=payload,
                headers={
                    "Content-Type": ARROW_STREAM_MIME,
                    "X-Thulean-Predict-Ms": "3.1",
                    "X-Thulean-Cache-Hit": "true",
                    "X-Thulean-Context-Id": "ctx-demo",
                },
            )
        if request.method == "DELETE" and request.url.path == "/v1/contexts/ctx-demo":
            return httpx.Response(200, json={"deleted": True, "context_id": "ctx-demo"})
        return httpx.Response(404, json={"detail": "Not found"})

    with ThuleanClient(api_key="thu_live_test", transport=httpx.MockTransport(handler)) as client:
        pred = client.predict(
            {"x": [1, 2, 3, 4], "y": ["no", "no", "yes", "yes"]},
            {"x": [1.5, 3.5]},
            target="y",
            task="classification",
            preset="fast",
        )
        assert pred.predictions == ["no", "yes"]
        assert pred.classes == ("no", "yes")
        assert pred.probabilities is not None and pred.probabilities.shape == (2, 2)
        assert pred.predict_ms == pytest.approx(12.5)

        ctx = client.create_context(
            {"x": [1.0, 2.0, 3.0, 4.0], "y": [10.0, 20.0, 30.0, 40.0]},
            target="y",
            task="regression",
            context_id="ctx-demo",
        )
        reg = ctx.predict({"x": [1.5, 2.5]})
        assert isinstance(reg.predictions, np.ndarray)
        assert reg.predictions.tolist() == pytest.approx([10.5, 20.25])
        assert reg.cache_hit is True
        assert reg.context_id == "ctx-demo"
        assert ctx.delete() is True


def test_typed_errors() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/usage":
            return httpx.Response(401, json={"detail": "Invalid API key"})
        if request.url.path == "/v1/models":
            return httpx.Response(
                429,
                json={"detail": "Daily row quota exceeded", "error_type": "quota_exceeded"},
                headers={
                    "Retry-After": "3600",
                    "X-RateLimit-Rows-Remaining": "0",
                    "X-RateLimit-Requests-Remaining": "12",
                    "X-RateLimit-Rows-Reset": "1800000000",
                },
            )
        return httpx.Response(500, json={"detail": "Upstream error"})

    with ThuleanClient(api_key="bad", transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(AuthenticationError) as exc_auth:
            client.usage()
        assert exc_auth.value.status_code == 401
        assert "Invalid API key" in str(exc_auth.value)

        with pytest.raises(RateLimitError) as exc_rl:
            client.model_info()
        assert exc_rl.value.retry_after == 3600.0
        assert exc_rl.value.rows_remaining == 0
        assert exc_rl.value.requests_remaining == 12
        assert exc_rl.value.reset_at == 1800000000

        with pytest.raises(APIError) as exc_api:
            client.health()
        assert exc_api.value.status_code == 500
