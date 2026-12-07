"""Unit tests for local stdio MCP server (`thulean-mcp`) with local CSV/Parquet support."""

from __future__ import annotations

import httpx
import orjson
import pyarrow as pa
import pyarrow.csv as pacsv
import pyarrow.parquet as pq

from thulean.client import ThuleanClient
from thulean.codec import ARROW_CLASSES_META_KEY, ARROW_STREAM_MIME, encode_arrow_stream
from thulean.mcp import LocalMCPServer


def _mock_arrow_prediction_response(preds: list[str], probs: list[list[float]]) -> httpx.Response:
    table = pa.table(
        {
            "prediction": preds,
            "prob_no": [p[0] for p in probs],
            "prob_yes": [p[1] for p in probs],
        }
    ).replace_schema_metadata({ARROW_CLASSES_META_KEY: orjson.dumps(["no", "yes"])})
    return httpx.Response(
        200,
        content=encode_arrow_stream(table),
        headers={
            "Content-Type": ARROW_STREAM_MIME,
            "X-Thulean-Predict-Ms": "12.5",
            "X-Thulean-Fit-Ms": "0.0",
            "X-Thulean-Cache-Hit": "true",
            "X-Thulean-Batch-Size": "1",
            "X-Thulean-Context-Id": "ctx-local-1",
        },
    )


def _make_mock_client() -> ThuleanClient:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path == "/v1/usage":
            return httpx.Response(200, json={"key_id": "key_test", "rows_remaining": 25000})
        if request.method == "POST" and request.url.path == "/v1/contexts":
            return httpx.Response(
                201,
                json={
                    "context_id": request.url.params.get("context_id", "ctx-local-1"),
                    "task": request.url.params.get("task", "classification"),
                    "target": request.url.params.get("target", "churn"),
                    "n_support": 4,
                    "n_features": 2,
                    "fit_ms": 110.0,
                },
            )
        if request.method == "GET" and request.url.path == "/v1/contexts/ctx-local-1":
            return httpx.Response(
                200,
                json={
                    "context_id": "ctx-local-1",
                    "task": "classification",
                    "target": "churn",
                    "n_support": 4,
                    "n_features": 2,
                },
            )
        if request.method == "POST" and request.url.path == "/v1/contexts/ctx-local-1/predict":
            return _mock_arrow_prediction_response(["no", "yes"], [[0.8, 0.2], [0.1, 0.9]])
        if request.method == "POST" and request.url.path == "/v1/predict":
            return _mock_arrow_prediction_response(["yes", "no"], [[0.3, 0.7], [0.9, 0.1]])
        if request.method == "DELETE" and request.url.path == "/v1/contexts/ctx-local-1":
            return httpx.Response(200, json={"deleted": True})
        return httpx.Response(404, json={"detail": "not found"})

    return ThuleanClient(api_key="thu_live_test", transport=httpx.MockTransport(handler))


def test_local_mcp_initialize_and_tools_list():
    with _make_mock_client() as client:
        srv = LocalMCPServer(client)
        init = srv.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {"protocolVersion": "2025-06-18", "capabilities": {}},
            }
        )
        assert init is not None
        assert init["result"]["serverInfo"]["name"] == "thulean-mcp-local"
        assert srv.handle_message({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None

        listed = srv.handle_message({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        assert listed is not None
        names = {t["name"] for t in listed["result"]["tools"]}
        assert {"thulean_fit_file", "thulean_predict_file", "thulean_predict_oneshot_file"}.issubset(
            names
        )


def test_local_mcp_fit_predict_and_write_csv_parquet(tmp_path):
    train_csv = tmp_path / "train.csv"
    train_csv.write_text("age,income,churn\n30,50000,no\n45,90000,no\n22,25000,yes\n28,32000,yes\n")

    test_parquet = tmp_path / "test.parquet"
    pq.write_table(
        pa.table({"age": [40, 21], "income": [80000, 20000], "churn": ["no", "yes"]}),
        test_parquet,
    )
    out_csv = tmp_path / "preds.csv"
    out_pq = tmp_path / "preds.parquet"

    with _make_mock_client() as client:
        srv = LocalMCPServer(client)

        fit_res = srv.call_tool(
            "thulean_fit_file",
            {
                "file_path": str(train_csv),
                "target": "churn",
                "task": "classification",
                "context_id": "ctx-local-1",
            },
        )
        assert fit_res["isError"] is False
        assert fit_res["structuredContent"]["context_id"] == "ctx-local-1"

        # Predict from Parquet (auto-drops ground-truth 'churn' column) and save CSV output
        pred_res = srv.call_tool(
            "thulean_predict_file",
            {
                "context_id": "ctx-local-1",
                "file_path": str(test_parquet),
                "output_path": str(out_csv),
            },
        )
        assert pred_res["isError"] is False
        sc = pred_res["structuredContent"]
        assert sc["n_rows"] == 2
        assert sc["predictions_preview"] == ["no", "yes"]
        assert out_csv.is_file()
        written = pacsv.read_csv(out_csv)
        assert written.column("prediction").to_pylist() == ["no", "yes"]
        assert "prob_yes" in written.column_names

        # One-shot from local files writing Parquet output
        one_res = srv.call_tool(
            "thulean_predict_oneshot_file",
            {
                "support_path": str(train_csv),
                "query_path": str(test_parquet),
                "target": "churn",
                "task": "classification",
                "output_path": str(out_pq),
            },
        )
        assert one_res["isError"] is False
        assert pq.read_table(out_pq).column("prediction").to_pylist() == ["yes", "no"]

        # Missing file returns clean MCP tool error
        bad_res = srv.call_tool(
            "thulean_fit_file",
            {"file_path": str(tmp_path / "missing.csv"), "target": "y", "task": "classification"},
        )
        assert bad_res["isError"] is True
