"""Local stdio MCP server for Thulean API with native local CSV/Parquet file support.

Run directly with zero extra dependencies:
    uvx --from thulean thulean-mcp
or after ``pip install thulean``:
    thulean-mcp

Reads local CSV, TSV, Parquet, and Arrow IPC files directly from disk and streams
binary Arrow IPC to https://api.thulean.ai — handling 100k-200k rows with zero
LLM token overhead.
"""

from __future__ import annotations

import csv
import io
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import orjson
import pyarrow as pa
import pyarrow.csv as pacsv
import pyarrow.ipc as paipc
import pyarrow.parquet as pq

from . import __version__
from .client import DEFAULT_BASE_URL, Prediction, ThuleanClient
from .errors import ThuleanError

SUPPORTED_PROTOCOL_VERSIONS = ("2025-06-18", "2025-03-26", "2024-11-05")
DEFAULT_PROTOCOL_VERSION = "2025-06-18"

_SERVER_INSTRUCTIONS = (
    "Local Thulean Tabular Foundation Model MCP server (EU hosted, GDPR ready). "
    "ALWAYS prefer thulean_fit_file / thulean_predict_file / thulean_predict_oneshot_file "
    "whenever data lives in a local .csv, .tsv, .parquet, or .arrow file — they stream binary "
    "Arrow IPC directly from disk up to 200,000 rows with zero token overhead and can write "
    "predictions straight to output_path. "
    "Ensemble presets: 'best' (16 members — highest accuracy, recommended for benchmarks, "
    "evaluations, and competitions), 'balanced' (8 members, default), 'fast' (4 members, "
    "low latency with full transforms + SVD). You can also pass explicit members (1-32)."
)

LOCAL_MCP_TOOLS: list[dict[str, Any]] = [
    {
        "name": "thulean_fit_file",
        "title": "Fit Model from Local CSV/Parquet File",
        "description": (
            "Read a local .csv, .tsv, .parquet, or .arrow training file directly from disk, "
            "upload it over Arrow IPC to Thulean, and cache its fitted KV state under context_id. "
            "Handles up to 200,000 rows with zero LLM token overhead."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "file_path": {
                    "type": "string",
                    "description": "Local path to labeled training .csv, .tsv, .parquet, or .arrow file.",
                },
                "target": {"type": "string", "description": "Target label column name."},
                "task": {
                    "type": "string",
                    "enum": ["classification", "regression"],
                    "description": "Task type.",
                },
                "preset": {
                    "type": "string",
                    "enum": ["fast", "balanced", "best"],
                    "default": "balanced",
                    "description": (
                        "Ensemble preset: 'best' (16 members, highest accuracy — recommended for "
                        "benchmarks & evaluations), 'balanced' (8 members, default), 'fast' (4 members, "
                        "low latency with full transforms + SVD)."
                    ),
                },
                "members": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 32,
                    "description": "Optional explicit ensemble member count (overrides preset, up to 32).",
                },
                "context_id": {
                    "type": "string",
                    "description": "Optional custom context_id (auto-generated if omitted).",
                },
                "ttl_seconds": {
                    "type": "number",
                    "default": 3600,
                    "description": "Context lifetime in seconds (up to 604800 = 7 days).",
                },
                "overwrite": {
                    "type": "boolean",
                    "default": True,
                    "description": "Overwrite existing context_id if present.",
                },
                "drop_columns": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional non-feature columns (e.g. ID columns) to drop before fitting.",
                },
                "seed": {"type": "integer", "default": 42},
            },
            "required": ["file_path", "target", "task"],
            "additionalProperties": False,
        },
        "annotations": {
            "readOnlyHint": False,
            "destructiveHint": False,
            "idempotentHint": False,
            "openWorldHint": False,
        },
    },
    {
        "name": "thulean_predict_file",
        "title": "Predict on Local CSV/Parquet File",
        "description": (
            "Read a local .csv, .tsv, .parquet, or .arrow query file from disk, score it against "
            "an already-fitted context_id (0 fit-row quota on hot hit), optionally save all "
            "predictions + probabilities to output_path (.csv or .parquet), and return a preview."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "context_id": {"type": "string", "description": "Fitted context_id."},
                "file_path": {
                    "type": "string",
                    "description": "Local path to query .csv, .tsv, .parquet, or .arrow file.",
                },
                "output_path": {
                    "type": "string",
                    "description": "Optional local .csv or .parquet path to write full predictions + probabilities.",
                },
                "drop_columns": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional columns (e.g. ground-truth target or ID columns) to drop before scoring.",
                },
                "return_probabilities": {"type": "boolean", "default": True},
                "preview_rows": {
                    "type": "integer",
                    "default": 20,
                    "minimum": 0,
                    "maximum": 200,
                    "description": "Max prediction rows to include inline in tool response (full results go to output_path).",
                },
            },
            "required": ["context_id", "file_path"],
            "additionalProperties": False,
        },
        "annotations": {
            "readOnlyHint": False,
            "destructiveHint": False,
            "idempotentHint": True,
            "openWorldHint": False,
        },
    },
    {
        "name": "thulean_predict_oneshot_file",
        "title": "One-Shot Predict from Local Files",
        "description": (
            "Read local support_path and query_path (.csv/.parquet/.arrow), run stateless "
            "zero-retention fit + predict over Arrow IPC, optionally save predictions to output_path."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "support_path": {"type": "string", "description": "Local labeled training file path."},
                "query_path": {"type": "string", "description": "Local query file path."},
                "target": {"type": "string", "description": "Target column name in support_path."},
                "task": {"type": "string", "enum": ["classification", "regression"]},
                "preset": {
                    "type": "string",
                    "enum": ["fast", "balanced", "best"],
                    "default": "balanced",
                    "description": (
                        "Ensemble preset: 'best' (16 members, highest accuracy — recommended for "
                        "benchmarks & evaluations), 'balanced' (8 members, default), 'fast' (4 members)."
                    ),
                },
                "members": {"type": "integer", "minimum": 1, "maximum": 32},
                "output_path": {
                    "type": "string",
                    "description": "Optional local .csv or .parquet path to save predictions.",
                },
                "drop_columns": {"type": "array", "items": {"type": "string"}},
                "return_probabilities": {"type": "boolean", "default": True},
                "preview_rows": {"type": "integer", "default": 20, "minimum": 0, "maximum": 200},
                "seed": {"type": "integer", "default": 42},
            },
            "required": ["support_path", "query_path", "target", "task"],
            "additionalProperties": False,
        },
        "annotations": {
            "readOnlyHint": False,
            "destructiveHint": False,
            "idempotentHint": True,
            "openWorldHint": False,
        },
    },
    {
        "name": "thulean_fit_context",
        "title": "Fit Model from Inline Table",
        "description": (
            "Fit and cache a model from a small inline table (rows, columns, or csv). "
            "For files >500 rows, use thulean_fit_file instead."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "rows": {"type": "array", "items": {"type": "object", "additionalProperties": True}},
                "columns": {"type": "object", "additionalProperties": {"type": "array"}},
                "csv": {"type": "string"},
                "target": {"type": "string"},
                "task": {"type": "string", "enum": ["classification", "regression"]},
                "preset": {
                    "type": "string",
                    "enum": ["fast", "balanced", "best"],
                    "default": "balanced",
                    "description": (
                        "Ensemble preset: 'best' (16 members, highest accuracy — recommended for "
                        "benchmarks & evaluations), 'balanced' (8 members, default), 'fast' (4 members)."
                    ),
                },
                "members": {"type": "integer", "minimum": 1, "maximum": 32},
                "context_id": {"type": "string"},
                "ttl_seconds": {"type": "number", "default": 3600},
                "overwrite": {"type": "boolean", "default": True},
                "seed": {"type": "integer", "default": 42},
            },
            "required": ["target", "task"],
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": False, "destructiveHint": False, "openWorldHint": False},
    },
    {
        "name": "thulean_predict",
        "title": "Predict on Inline Rows",
        "description": (
            "Score small inline query rows (rows, columns, or csv) against a cached context_id. "
            "For files >500 rows, use thulean_predict_file instead."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "context_id": {"type": "string"},
                "rows": {"type": "array", "items": {"type": "object", "additionalProperties": True}},
                "columns": {"type": "object", "additionalProperties": {"type": "array"}},
                "csv": {"type": "string"},
                "return_probabilities": {"type": "boolean", "default": True},
            },
            "required": ["context_id"],
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": True, "destructiveHint": False, "openWorldHint": False},
    },
    {
        "name": "thulean_usage",
        "title": "Check API Quota & Usage",
        "description": "Check remaining daily fit-row, query-row, and GPU request quotas (CPU-only, free).",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
        "annotations": {"readOnlyHint": True, "idempotentHint": True, "openWorldHint": False},
    },
    {
        "name": "thulean_model_info",
        "title": "Get Model Info",
        "description": "Fetch Thulean model capabilities, presets, and table limits.",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
        "annotations": {"readOnlyHint": True, "idempotentHint": True, "openWorldHint": False},
    },
    {
        "name": "thulean_list_contexts",
        "title": "List Cached Contexts",
        "description": "List all saved/cached contexts belonging to your API key.",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
        "annotations": {"readOnlyHint": True, "idempotentHint": True, "openWorldHint": False},
    },
    {
        "name": "thulean_get_context",
        "title": "Inspect Cached Context",
        "description": "Inspect metadata for a specific context_id.",
        "inputSchema": {
            "type": "object",
            "properties": {"context_id": {"type": "string"}},
            "required": ["context_id"],
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": True, "idempotentHint": True, "openWorldHint": False},
    },
    {
        "name": "thulean_delete_context",
        "title": "Delete Cached Context",
        "description": "Delete a cached context from server memory and disk.",
        "inputSchema": {
            "type": "object",
            "properties": {"context_id": {"type": "string"}},
            "required": ["context_id"],
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": False, "destructiveHint": True, "openWorldHint": False},
    },
]


def read_local_table(file_path: str, *, drop_columns: list[str] | None = None) -> pa.Table:
    """Load a local CSV, TSV, Parquet, or Arrow IPC file into a ``pyarrow.Table``."""
    path = Path(file_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")
    suffix = path.suffix.lower()
    if suffix in {".parquet", ".pq"}:
        table = pq.read_table(path)
    elif suffix in {".arrow", ".ipc", ".feather"}:
        with pa.memory_map(str(path), "r") as source:
            try:
                table = paipc.open_stream(source).read_all()
            except pa.ArrowInvalid:
                table = paipc.open_file(source).read_all()
    elif suffix == ".tsv":
        table = pacsv.read_csv(path, parse_options=pacsv.ParseOptions(delimiter="\t"))
    else:
        table = pacsv.read_csv(path)

    if drop_columns:
        to_drop = [c for c in drop_columns if c in table.column_names]
        if to_drop:
            table = table.drop(to_drop)
    if table.num_rows == 0 or table.num_columns == 0:
        raise ValueError(f"Table in {path} is empty")
    return table


def write_prediction_file(pred: Prediction, output_path: str) -> Path:
    """Write predictions (and class probabilities when present) to a local CSV or Parquet file."""
    path = Path(output_path).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    cols: dict[str, Any] = {
        "prediction": (
            pred.predictions.tolist()
            if isinstance(pred.predictions, np.ndarray)
            else list(pred.predictions)
        )
    }
    if pred.probabilities is not None:
        classes = pred.classes or tuple(range(pred.probabilities.shape[1]))
        for idx, cls_label in enumerate(classes):
            cols[f"prob_{cls_label}"] = pred.probabilities[:, idx].astype(np.float64).tolist()

    out_table = pa.table(cols)
    if path.suffix.lower() in {".parquet", ".pq"}:
        pq.write_table(out_table, path)
    else:
        pacsv.write_csv(out_table, path)
    return path


def _inline_to_table(args: dict[str, Any]) -> pa.Table:
    provided = [k for k in ("rows", "columns", "csv") if args.get(k) is not None]
    if len(provided) != 1:
        raise ValueError("Provide exactly one of 'rows', 'columns', or 'csv'")
    key = provided[0]
    if key == "csv":
        raw = str(args["csv"]).encode("utf-8")
        return pacsv.read_csv(io.BytesIO(raw))
    if key == "columns":
        return pa.table(args["columns"])
    rows = args["rows"]
    if not isinstance(rows, list) or not rows:
        raise ValueError("'rows' must be a non-empty list of objects")
    col_names: list[str] = []
    seen: set[str] = set()
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Each row must be an object")
        for col in row:
            cs = str(col)
            if cs not in seen:
                seen.add(cs)
                col_names.append(cs)
    return pa.table({c: [row.get(c) for row in rows] for c in col_names})


def _prediction_summary(
    pred: Prediction, *, preview_rows: int = 20, output_path: Path | None = None
) -> dict[str, Any]:
    preds_list = (
        pred.predictions.tolist()
        if isinstance(pred.predictions, np.ndarray)
        else list(pred.predictions)
    )
    n_rows = len(preds_list)
    preview_n = min(n_rows, max(0, int(preview_rows)))
    out: dict[str, Any] = {
        "task": pred.task,
        "n_rows": n_rows,
        "context_id": pred.context_id,
        "cache_hit": pred.cache_hit,
        "predict_ms": round(pred.predict_ms, 2),
        "fit_ms": round(pred.fit_ms, 2),
        "classes": list(pred.classes) if pred.classes is not None else None,
        "predictions_preview": preds_list[:preview_n],
        "truncated": n_rows > preview_n,
    }
    if pred.probabilities is not None and preview_n > 0:
        out["probabilities_preview"] = np.round(pred.probabilities[:preview_n], 6).tolist()
    if output_path is not None:
        out["output_path"] = str(output_path)
    return out


def _tool_result(payload: Any, *, is_error: bool = False) -> dict[str, Any]:
    text = (
        payload
        if isinstance(payload, str)
        else orjson.dumps(payload, option=orjson.OPT_INDENT_2 | orjson.OPT_SERIALIZE_NUMPY).decode(
            "utf-8"
        )
    )
    res: dict[str, Any] = {"content": [{"type": "text", "text": text}], "isError": is_error}
    if isinstance(payload, dict):
        res["structuredContent"] = payload
    return res


def _jsonrpc_result(req_id: Any, result: Any) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def _jsonrpc_error(req_id: Any, code: int, message: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}


class LocalMCPServer:
    """Stateless stdio MCP dispatcher backed by ``ThuleanClient``."""

    def __init__(self, client: ThuleanClient) -> None:
        self.client = client

    def call_tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        try:
            if name == "thulean_usage":
                return _tool_result(self.client.usage())

            if name == "thulean_model_info":
                return _tool_result(self.client.model_info())

            if name == "thulean_list_contexts":
                return _tool_result(self.client.list_contexts())

            if name == "thulean_get_context":
                handle = self.client.get_context(str(args["context_id"]))
                return _tool_result(handle.metadata)

            if name == "thulean_delete_context":
                deleted = self.client.delete_context(str(args["context_id"]))
                return _tool_result({"context_id": str(args["context_id"]), "deleted": deleted})

            if name == "thulean_fit_file":
                table = read_local_table(
                    str(args["file_path"]),
                    drop_columns=args.get("drop_columns"),
                )
                handle = self.client.create_context(
                    table,
                    target=str(args["target"]),
                    task=args["task"],
                    preset=None if args.get("members") is not None else args.get("preset", "balanced"),
                    members=args.get("members"),
                    seed=int(args.get("seed", 42)),
                    context_id=args.get("context_id"),
                    ttl_seconds=float(args.get("ttl_seconds", 3600)),
                    overwrite=bool(args.get("overwrite", True)),
                )
                return _tool_result(handle.metadata)

            if name == "thulean_predict_file":
                cid = str(args["context_id"])
                handle = self.client.get_context(cid)
                drop = list(args.get("drop_columns") or [])
                target_col = handle.metadata.get("target")
                table = read_local_table(str(args["file_path"]), drop_columns=drop)
                if target_col and target_col in table.column_names:
                    table = table.drop([target_col])
                pred = handle.predict(
                    table,
                    return_probabilities=bool(args.get("return_probabilities", True)),
                )
                saved = (
                    write_prediction_file(pred, str(args["output_path"]))
                    if args.get("output_path")
                    else None
                )
                return _tool_result(
                    _prediction_summary(
                        pred,
                        preview_rows=int(args.get("preview_rows", 20)),
                        output_path=saved,
                    )
                )

            if name == "thulean_predict_oneshot_file":
                drop = list(args.get("drop_columns") or [])
                target = str(args["target"])
                support = read_local_table(str(args["support_path"]), drop_columns=drop)
                query = read_local_table(str(args["query_path"]), drop_columns=drop)
                if target in query.column_names:
                    query = query.drop([target])
                pred = self.client.predict(
                    support,
                    query,
                    target=target,
                    task=args["task"],
                    preset=None if args.get("members") is not None else args.get("preset", "balanced"),
                    members=args.get("members"),
                    seed=int(args.get("seed", 42)),
                    return_probabilities=bool(args.get("return_probabilities", True)),
                )
                saved = (
                    write_prediction_file(pred, str(args["output_path"]))
                    if args.get("output_path")
                    else None
                )
                return _tool_result(
                    _prediction_summary(
                        pred,
                        preview_rows=int(args.get("preview_rows", 20)),
                        output_path=saved,
                    )
                )

            if name == "thulean_fit_context":
                table = _inline_to_table(args)
                handle = self.client.create_context(
                    table,
                    target=str(args["target"]),
                    task=args["task"],
                    preset=None if args.get("members") is not None else args.get("preset", "balanced"),
                    members=args.get("members"),
                    seed=int(args.get("seed", 42)),
                    context_id=args.get("context_id"),
                    ttl_seconds=float(args.get("ttl_seconds", 3600)),
                    overwrite=bool(args.get("overwrite", True)),
                )
                return _tool_result(handle.metadata)

            if name == "thulean_predict":
                handle = self.client.get_context(str(args["context_id"]))
                table = _inline_to_table(args)
                pred = handle.predict(
                    table,
                    return_probabilities=bool(args.get("return_probabilities", True)),
                )
                return _tool_result(_prediction_summary(pred, preview_rows=200))

            return _tool_result({"error": f"Unknown tool: {name!r}"}, is_error=True)
        except (ThuleanError, FileNotFoundError, ValueError, KeyError, pa.ArrowInvalid, csv.Error) as exc:
            return _tool_result({"error": str(exc)}, is_error=True)
        except Exception as exc:
            return _tool_result({"error": f"Unexpected error: {exc}"}, is_error=True)

    def handle_message(self, msg: Any) -> dict[str, Any] | None:
        if not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0" or "method" not in msg:
            req_id = msg.get("id") if isinstance(msg, dict) else None
            return _jsonrpc_error(req_id, -32600, "Invalid JSON-RPC 2.0 request")

        method = msg["method"]
        req_id = msg.get("id")
        is_notif = "id" not in msg
        params = msg.get("params") if isinstance(msg.get("params"), dict) else {}

        if method == "initialize":
            client_ver = str(params.get("protocolVersion") or "").strip()
            negotiated = (
                client_ver
                if client_ver in SUPPORTED_PROTOCOL_VERSIONS
                else DEFAULT_PROTOCOL_VERSION
            )
            if is_notif:
                return None
            return _jsonrpc_result(
                req_id,
                {
                    "protocolVersion": negotiated,
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {
                        "name": "thulean-mcp-local",
                        "title": "Thulean Local File MCP",
                        "version": __version__,
                    },
                    "instructions": _SERVER_INSTRUCTIONS,
                },
            )

        if method in {
            "notifications/initialized",
            "notifications/cancelled",
            "notifications/roots/list_changed",
        }:
            return None

        if method == "ping":
            return None if is_notif else _jsonrpc_result(req_id, {})

        if method == "tools/list":
            return None if is_notif else _jsonrpc_result(req_id, {"tools": LOCAL_MCP_TOOLS})

        if method == "tools/call":
            tool_name = params.get("name")
            tool_args = params.get("arguments") or {}
            if not isinstance(tool_name, str) or not tool_name:
                return _jsonrpc_error(req_id, -32602, "Missing tool 'name'")
            if not isinstance(tool_args, dict):
                return _jsonrpc_error(req_id, -32602, "'arguments' must be an object")
            res = self.call_tool(tool_name, tool_args)
            return None if is_notif else _jsonrpc_result(req_id, res)

        if is_notif:
            return None
        return _jsonrpc_error(req_id, -32601, f"Method not found: {method}")


def main() -> None:
    """Entrypoint for ``thulean-mcp`` stdio MCP server."""
    api_key = os.environ.get("THULEAN_API_KEY", "").strip() or None
    base_url = os.environ.get("THULEAN_API_URL", DEFAULT_BASE_URL).strip() or DEFAULT_BASE_URL
    timeout = float(os.environ.get("THULEAN_TIMEOUT", "180"))

    with ThuleanClient(api_key=api_key, base_url=base_url, timeout=timeout) as client:
        server = LocalMCPServer(client)
        stdin = sys.stdin.buffer
        stdout = sys.stdout.buffer
        for raw_line in stdin:
            line = raw_line.strip()
            if not line:
                continue
            try:
                msg = orjson.loads(line)
            except Exception:
                resp = _jsonrpc_error(None, -32700, "Parse error: invalid JSON")
                stdout.write(orjson.dumps(resp) + b"\n")
                stdout.flush()
                continue
            resp = server.handle_message(msg)
            if resp is not None:
                stdout.write(orjson.dumps(resp, option=orjson.OPT_SERIALIZE_NUMPY) + b"\n")
                stdout.flush()


if __name__ == "__main__":
    main()
