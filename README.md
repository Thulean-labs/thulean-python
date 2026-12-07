# Thulean Python SDK

Official lightweight Python SDK for [Thulean](https://thulean.ai)'s Tabular Foundation Model API (`https://api.thulean.ai`).

- **Scikit-learn–style API** (`ThuleanClassifier` & `ThuleanRegressor` with `.fit(X, y)`, `.predict(X)`, `.predict_proba(X)`, `.score(X, y)`)
- **Zero PyTorch / ML runtime required** — thin client over Apache Arrow IPC (`httpx`, `pyarrow`, `numpy`, `orjson`)
- Accepts `pandas.DataFrame`, `polars.DataFrame`, `pyarrow.Table`, 2D `numpy.ndarray`, `dict`, or `list[dict]`
- EU-hosted inference and control plane (`eu-north-1` / `region="eu"`), zero training on customer data

## Installation

```bash
pip install thulean
```

## Quickstart

Set your API key (request early access at [app.thulean.ai/signup](https://app.thulean.ai/signup)):

```bash
export THULEAN_API_KEY="thu_live_..."
```

### Classification (`ThuleanClassifier`)

```python
from thulean import ThuleanClassifier

clf = ThuleanClassifier(preset="balanced")  # "fast", "balanced", or "best"
clf.fit(X_train, y_train)

preds = clf.predict(X_test)
probs = clf.predict_proba(X_test)  # columns aligned with clf.classes_
acc = clf.score(X_test, y_test)
```

### Regression (`ThuleanRegressor`)

```python
from thulean import ThuleanRegressor

reg = ThuleanRegressor(preset="balanced")
reg.fit(X_train, y_train)

preds = reg.predict(X_test)
r2 = reg.score(X_test, y_test)
```

### Works with `pandas`, `polars`, `numpy`, and `sklearn.pipeline.Pipeline`

```python
import pandas as pd
from sklearn.model_selection import train_test_split
from thulean import ThuleanClassifier

df = pd.read_parquet("churn.parquet")
X_train, X_test, y_train, y_test = train_test_split(
    df.drop(columns=["churn"]), df["churn"], test_size=0.2, random_state=42
)

with ThuleanClassifier(preset="balanced") as clf:
    clf.fit(X_train, y_train)
    probs = clf.predict_proba(X_test)
    print("Accuracy:", clf.score(X_test, y_test))
    clf.delete_context()  # optional: immediately remove cached support state
```

### Saving & Reusing Fitted Models (KV Cache Reuse)

Give your model a `context_id` so the server keeps its encoded KV cache warm (default 7-day server persistence) and reuse it across scripts, notebooks, or serving workers without re-fitting:

```python
# Train script — fits once (counts against daily fit_rows quota)
clf = ThuleanClassifier(context_id="churn-v1", preset="balanced")
clf.fit(X_train, y_train)
clf.save("churn-v1.thulean")  # optional local file (never writes your API key)

# Serving script (separate process) — zero re-fitting, instant KV cache reuse!
clf = ThuleanClassifier.from_context("churn-v1")
# Or: clf = ThuleanClassifier.load("churn-v1.thulean")
probs = clf.predict_proba(X_new)
```

### Strict Zero-Retention Mode (`cache_context=False`)

By default, `.fit(X, y)` caches the encoded support context on the GPU so repeated `.predict(X)` calls run in milliseconds. For strict zero-disk-retention GDPR workflows, pass `cache_context=False` to run stateless in-memory predictions via `POST /v1/predict`:

```python
clf = ThuleanClassifier(cache_context=False)
clf.fit(X_train, y_train)   # stays in local memory only
preds = clf.predict(X_test) # stateless GPU forward pass, zero disk writes
```

### Low-level Client & Quota Inspection (`ThuleanClient`)

```python
from thulean import RateLimitError, ThuleanClient

client = ThuleanClient()
print(client.usage())  # check remaining daily rows & GPU requests (free)
```

## MCP Server (Local CSV/Parquet Files & Remote HTTP)

For **local CSV/Parquet files up to 200k rows** with zero LLM token overhead (Cursor, Claude Code, Antigravity, Claude Desktop, VS Code):

```json
{
  "mcpServers": {
    "thulean": {
      "command": "uvx",
      "args": ["--from", "thulean", "thulean-mcp"],
      "env": {
        "THULEAN_API_KEY": "thu_live_..."
      }
    }
  }
}
```

Tools include `thulean_fit_file`, `thulean_predict_file` (with `output_path` to save full CSV/Parquet predictions to disk), `thulean_predict_oneshot_file`, plus inline and context-management tools.

For **remote zero-install Streamable HTTP MCP** (inline tables or HTTPS `.csv`/`.parquet` URLs via `data_url`):

```json
{
  "mcpServers": {
    "thulean": {
      "url": "https://api.thulean.ai/mcp",
      "headers": {
        "Authorization": "Bearer thu_live_..."
      }
    }
  }
}
```

## Documentation & Support

- API & MCP Documentation: [https://api.thulean.ai/docs](https://api.thulean.ai/docs)
- Contact: `tom@thulean.ai`
