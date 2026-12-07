"""Official synchronous Python SDK for Thulean's Tabular Foundation Model API."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Literal

import httpx
import numpy as np
import orjson
import pyarrow as pa
import pyarrow.ipc as paipc

from .codec import ARROW_CLASSES_META_KEY, ARROW_STREAM_MIME, encode_arrow_stream, to_arrow_table
from .errors import raise_for_response

DEFAULT_BASE_URL = "https://api.thulean.ai"

TaskType = Literal["classification", "regression"]
PresetType = Literal["fast", "balanced", "best"]


@dataclass(frozen=True)
class Prediction:
    """Decoded prediction returned by ``ThuleanClient`` or ``ContextHandle``."""

    task: TaskType
    predictions: np.ndarray | list[Any]
    probabilities: np.ndarray | None
    classes: tuple[Any, ...] | None
    predict_ms: float
    fit_ms: float
    cache_hit: bool
    batch_size: int
    context_id: str | None
    rehydrated: bool = False


# Alias preserved for backwards compatibility with earlier thulean_api imports.
ClientPrediction = Prediction


def _decode_arrow_prediction(
    payload: bytes,
    *,
    headers: httpx.Headers,
    task: TaskType,
) -> Prediction:
    table = paipc.open_stream(pa.py_buffer(payload)).read_all()
    pred_col = table.column("prediction")
    if task == "regression":
        preds: np.ndarray | list[Any] = np.asarray(
            pred_col.to_numpy(zero_copy_only=False), dtype=np.float32
        )
        probs = None
        classes: tuple[Any, ...] | None = None
    else:
        preds = pred_col.to_pylist()
        meta = table.schema.metadata or {}
        raw_classes = meta.get(ARROW_CLASSES_META_KEY)
        prob_cols = [name for name in table.column_names if name.startswith("prob_")]
        if raw_classes is not None:
            classes = tuple(orjson.loads(raw_classes))
        elif prob_cols:
            classes = tuple(name[len("prob_") :] for name in prob_cols)
        else:
            classes = None
        if prob_cols:
            probs = np.column_stack(
                [
                    np.asarray(table.column(c).to_numpy(zero_copy_only=False), dtype=np.float32)
                    for c in prob_cols
                ]
            )
        else:
            probs = None

    return Prediction(
        task=task,
        predictions=preds,
        probabilities=probs,
        classes=classes,
        predict_ms=float(headers.get("x-thulean-predict-ms", "0")),
        fit_ms=float(headers.get("x-thulean-fit-ms", "0")),
        cache_hit=headers.get("x-thulean-cache-hit", "false").lower() == "true",
        batch_size=int(headers.get("x-thulean-batch-size", "1")),
        context_id=headers.get("x-thulean-context-id"),
        rehydrated=headers.get("x-thulean-rehydrated", "false").lower() == "true",
    )


class ContextHandle:
    """Handle to a cached support context on the Thulean API."""

    def __init__(self, client: ThuleanClient, metadata: dict[str, Any]) -> None:
        self._client = client
        self.metadata = metadata
        self.context_id: str = metadata["context_id"]
        self.task: TaskType = metadata["task"]

    def predict(self, query: Any, *, return_probabilities: bool = True) -> Prediction:
        """Score query rows against this cached context over zero-copy Arrow IPC."""
        arrow_bytes = encode_arrow_stream(to_arrow_table(query))
        resp = self._client._http.post(
            f"/v1/contexts/{self.context_id}/predict",
            params={"return_probabilities": str(return_probabilities).lower()},
            content=arrow_bytes,
            headers={
                "Content-Type": ARROW_STREAM_MIME,
                "Accept": ARROW_STREAM_MIME,
            },
        )
        raise_for_response(resp)
        return _decode_arrow_prediction(resp.content, headers=resp.headers, task=self.task)

    def delete(self) -> bool:
        """Delete this cached context from server memory and disk."""
        return self._client.delete_context(self.context_id)

    def __repr__(self) -> str:
        return f"ContextHandle(context_id={self.context_id!r}, task={self.task!r})"


class ThuleanClient:
    """Synchronous HTTP / Apache Arrow IPC client for the Thulean API.

    Parameters
    ----------
    api_key:
        Your Thulean API key (``thu_live_...``). Defaults to ``THULEAN_API_KEY`` env var.
    base_url:
        API base URL. Defaults to ``THULEAN_API_URL`` env var or ``https://api.thulean.ai``.
    timeout:
        Request timeout in seconds (default ``120.0``).
    transport:
        Optional custom ``httpx.BaseTransport`` (useful for testing).
    """

    def __init__(
        self,
        api_key: str | None = None,
        *,
        base_url: str | None = None,
        timeout: float = 120.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        resolved_key = api_key if api_key is not None else os.environ.get("THULEAN_API_KEY")
        resolved_url = (
            base_url
            if base_url is not None
            else os.environ.get("THULEAN_API_URL", DEFAULT_BASE_URL)
        ).rstrip("/")

        headers: dict[str, str] = {"User-Agent": "thulean-python/0.3.0"}
        if resolved_key:
            headers["Authorization"] = f"Bearer {resolved_key}"

        self.base_url = resolved_url
        self._http = httpx.Client(
            base_url=resolved_url,
            headers=headers,
            timeout=timeout,
            transport=transport,
            follow_redirects=True,
        )

    def close(self) -> None:
        """Close the underlying HTTP connection pool."""
        self._http.close()

    def __enter__(self) -> ThuleanClient:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def health(self) -> dict[str, Any]:
        """Check API gateway liveness (free, does not require auth)."""
        resp = self._http.get("/healthz")
        raise_for_response(resp)
        return resp.json()

    def ready(self) -> dict[str, Any]:
        """Check inference worker readiness."""
        resp = self._http.get("/readyz")
        raise_for_response(resp)
        return resp.json()

    def model_info(self) -> dict[str, Any]:
        """Fetch active model metadata, presets, and table size limits."""
        resp = self._http.get("/v1/models")
        raise_for_response(resp)
        return resp.json()

    def usage(self) -> dict[str, Any]:
        """Fetch this API key's daily row/request quotas, remaining balance, and 14-day history."""
        resp = self._http.get("/v1/usage")
        raise_for_response(resp)
        return resp.json()

    def list_contexts(self) -> dict[str, Any]:
        """List all cached support contexts owned by this API key."""
        resp = self._http.get("/v1/contexts")
        raise_for_response(resp)
        return resp.json()

    def get_context(self, context_id: str) -> ContextHandle:
        """Reconnect to an existing cached support context by ID without re-fitting."""
        resp = self._http.get(f"/v1/contexts/{context_id}")
        raise_for_response(resp)
        return ContextHandle(self, resp.json())

    def delete_context(self, context_id: str) -> bool:
        """Delete a cached support context by ID."""
        resp = self._http.delete(f"/v1/contexts/{context_id}")
        raise_for_response(resp)
        return bool(resp.json().get("deleted", False))

    def create_context(
        self,
        support: Any,
        *,
        target: str,
        task: TaskType = "classification",
        members: int | None = None,
        preset: PresetType | None = None,
        seed: int = 42,
        context_id: str | None = None,
        ttl_seconds: float | None = None,
        overwrite: bool = False,
    ) -> ContextHandle:
        """Upload a labeled support table via Arrow IPC and cache its KV state on the server."""
        arrow_bytes = encode_arrow_stream(to_arrow_table(support))
        params: dict[str, Any] = {"target": target, "task": task, "seed": seed}
        if members is not None:
            params["members"] = members
        if preset is not None:
            params["preset"] = preset
        if context_id is not None:
            params["context_id"] = context_id
        if ttl_seconds is not None:
            params["ttl_seconds"] = ttl_seconds
        if overwrite:
            params["overwrite"] = "true"

        resp = self._http.post(
            "/v1/contexts",
            params=params,
            content=arrow_bytes,
            headers={"Content-Type": ARROW_STREAM_MIME},
        )
        raise_for_response(resp)
        return ContextHandle(self, resp.json())

    def predict(
        self,
        support: Any,
        query: Any,
        *,
        target: str,
        task: TaskType = "classification",
        members: int | None = None,
        preset: PresetType | None = None,
        seed: int = 42,
        return_probabilities: bool = True,
    ) -> Prediction:
        """Stateless one-shot prediction sending support + query as binary Arrow IPC streams."""
        support_bytes = encode_arrow_stream(to_arrow_table(support))
        query_bytes = encode_arrow_stream(to_arrow_table(query))
        params: dict[str, Any] = {
            "target": target,
            "task": task,
            "seed": seed,
            "return_probabilities": str(return_probabilities).lower(),
        }
        if members is not None:
            params["members"] = members
        if preset is not None:
            params["preset"] = preset

        resp = self._http.post(
            "/v1/predict",
            params=params,
            files={
                "support": ("support.arrow", support_bytes, ARROW_STREAM_MIME),
                "query": ("query.arrow", query_bytes, ARROW_STREAM_MIME),
            },
            headers={"Accept": ARROW_STREAM_MIME},
        )
        raise_for_response(resp)
        return _decode_arrow_prediction(resp.content, headers=resp.headers, task=task)
