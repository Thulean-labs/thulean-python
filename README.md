# Thulean Python SDK

Official lightweight Python SDK for [Thulean](https://thulean.ai)'s Tabular Foundation Model API (`https://api.thulean.ai`).

- **Zero PyTorch / ML runtime required** — thin client over Apache Arrow IPC (`httpx`, `pyarrow`, `numpy`, `orjson`)
- Accepts `pandas.DataFrame`, `polars.DataFrame`, `pyarrow.Table`, `dict`, `list[dict]`, or 2D `numpy.ndarray`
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

### Stateless one-shot prediction (zero disk retention)

```python
from thulean import ThuleanClient

client = ThuleanClient()  # reads THULEAN_API_KEY, defaults to https://api.thulean.ai

support = {
    "age": [34, 51, 27, 45, 23, 60],
    "income": [62000, 95000, 41000, 78000, 32000, 120000],
    "home": ["rent", "mortgage", "rent", "own", "rent", "own"],
    "default": ["no", "no", "yes", "no", "yes", "no"],
}
query = {
    "age": [29, 55],
    "income": [48000, 110000],
    "home": ["rent", "own"],
}

res = client.predict(
    support,
    query,
    target="default",
    task="classification",   # or "regression"
    preset="balanced",       # "fast" (1), "balanced" (8), "best" (16)
)

print("Predictions:", res.predictions)
print("Classes:", res.classes)
print("Probabilities:", res.probabilities)
```

### Cached support context (millisecond repeated queries)

```python
import pandas as pd
from thulean import ThuleanClient

client = ThuleanClient()

# Check live daily quota (free)
print(client.usage())

train_df = pd.read_parquet("train.parquet")
test_df = pd.read_parquet("test.parquet").drop(columns=["churn"])

ctx = client.create_context(
    train_df,
    target="churn",
    task="classification",
    preset="balanced",
    context_id="churn-v1",
    ttl_seconds=86400,
)

res = ctx.predict(test_df, return_probabilities=True)
print(res.predictions[:5], res.classes)

# Delete immediately when done
ctx.delete()
```

### Handling rate limits

```python
from thulean import RateLimitError, ThuleanClient

client = ThuleanClient()
try:
    res = client.predict(support, query, target="default")
except RateLimitError as exc:
    print(f"Rate limited: {exc} (retry_after={exc.retry_after}s, rows_remaining={exc.rows_remaining})")
```

## Documentation & Support

- API Documentation: [https://app.thulean.ai/docs](https://app.thulean.ai/docs)
- Contact: `tom@thulean.ai`
