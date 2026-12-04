"""Official Python SDK for Thulean's Tabular Foundation Model API."""

from .client import DEFAULT_BASE_URL, ClientPrediction, ContextHandle, Prediction, ThuleanClient
from .errors import APIError, AuthenticationError, RateLimitError, TableError, ThuleanError

__version__ = "0.1.0"

__all__ = [
    "APIError",
    "AuthenticationError",
    "ClientPrediction",
    "ContextHandle",
    "DEFAULT_BASE_URL",
    "Prediction",
    "RateLimitError",
    "TableError",
    "ThuleanClient",
    "ThuleanError",
    "__version__",
]
