"""Lightweight client-side Apache Arrow IPC table serializer (no pandas required)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.ipc as paipc

from .errors import TableError

ARROW_STREAM_MIME = "application/vnd.apache.arrow.stream"
ARROW_CLASSES_META_KEY = b"thulean.classes"


def _sequence_to_arrow_array(values: Sequence[Any], name: str) -> pa.Array:
    if isinstance(values, np.ndarray):
        if values.ndim != 1:
            raise TableError(f"Column {name!r} must be 1D, got shape {values.shape}")
        if values.dtype.kind in {"i", "u"}:
            return pa.array(np.asarray(values, dtype=np.int64))
        if values.dtype.kind == "f":
            return pa.array(np.asarray(values, dtype=np.float32))
        if values.dtype.kind in {"b", "U", "S", "O"}:
            return pa.array(np.asarray(values, dtype=object).tolist())
        raise TableError(f"Column {name!r} has unsupported NumPy dtype {values.dtype}")

    try:
        return pa.array(list(values))
    except Exception as exc:
        raise TableError(f"Could not serialize column {name!r} to Arrow: {exc}") from exc


def _from_column_mapping(mapping: Mapping[str, Sequence[Any]]) -> pa.Table:
    if not mapping:
        raise TableError("Column mapping must not be empty")
    lengths = {len(v) for v in mapping.values()}
    if len(lengths) != 1:
        raise TableError(f"All columns must have equal length, got lengths {sorted(lengths)}")
    return pa.table({str(k): _sequence_to_arrow_array(v, str(k)) for k, v in mapping.items()})


def _from_rows(rows: Sequence[Mapping[str, Any]]) -> pa.Table:
    if not rows:
        raise TableError("Rows list must not be empty")
    seen: dict[str, None] = {}
    for row in rows:
        if not isinstance(row, Mapping):
            raise TableError("Each row must be a dict / mapping")
        for key in row:
            seen.setdefault(str(key), None)
    if not seen:
        raise TableError("Rows contain no columns")
    col_data = {col: [row.get(col, None) for row in rows] for col in seen}
    return _from_column_mapping(col_data)


def to_arrow_table(data: Any, columns: Sequence[str] | None = None) -> pa.Table:
    """Convert any common Python table object into a ``pyarrow.Table``.

    Supports:
    - ``pyarrow.Table``
    - ``polars.DataFrame`` (via ``.to_arrow()``)
    - ``pandas.DataFrame`` (via ``pyarrow.Table.from_pandas``)
    - ``dict[str, Sequence]`` (or ``{"columns": {...}}`` / ``{"rows": [...]}``)
    - ``list[dict]`` (list of row dicts)
    - 2D ``numpy.ndarray`` (with optional ``columns`` names, defaulting to ``f0, f1, ...``)
    """
    if isinstance(data, pa.Table):
        if data.num_columns == 0:
            raise TableError("Input Arrow table has no columns")
        return data

    if isinstance(data, Mapping):
        if "columns" in data and isinstance(data["columns"], Mapping):
            return _from_column_mapping(data["columns"])
        if "rows" in data and isinstance(data["rows"], Sequence):
            return _from_rows(data["rows"])
        return _from_column_mapping(data)

    if isinstance(data, np.ndarray):
        if data.ndim != 2:
            raise TableError(f"2D numpy array expected, got shape {data.shape}")
        _, n_cols = data.shape
        names = tuple(columns) if columns is not None else tuple(f"f{i}" for i in range(n_cols))
        if len(names) != n_cols:
            raise TableError(f"Got {len(names)} column names for {n_cols} columns")
        return pa.table(
            {names[j]: _sequence_to_arrow_array(data[:, j], names[j]) for j in range(n_cols)}
        )

    if hasattr(data, "to_arrow"):
        table = data.to_arrow()
        if not isinstance(table, pa.Table):
            raise TableError(f".to_arrow() returned {type(table).__name__}, expected pyarrow.Table")
        if table.num_columns == 0:
            raise TableError("Input table has no columns")
        return table

    if hasattr(data, "columns") and hasattr(data, "__getitem__"):
        try:
            table = pa.Table.from_pandas(data, preserve_index=False)
        except Exception as exc:
            raise TableError(f"Failed to convert DataFrame to Arrow: {exc}") from exc
        if table.num_columns == 0:
            raise TableError("Input DataFrame has no columns")
        return table

    if isinstance(data, Sequence) and not isinstance(data, (str, bytes)):
        return _from_rows(data)

    raise TableError(f"Unsupported table type: {type(data).__name__}")


def encode_arrow_stream(table: pa.Table) -> bytes:
    """Serialize a ``pyarrow.Table`` into an Apache Arrow IPC stream byte buffer."""
    sink = pa.BufferOutputStream()
    with paipc.new_stream(sink, table.schema) as writer:
        writer.write_table(table)
    return sink.getvalue().to_pybytes()
