"""Official Python SDK for Thulean's Tabular Foundation Model API."""

from .client import DEFAULT_BASE_URL, ClientPrediction, ContextHandle, Prediction, ThuleanClient
from .errors import (
    APIError,
    AuthenticationError,
    NotFittedError,
    RateLimitError,
    TableError,
    ThuleanError,
)
from .sklearn import ThuleanClassifier, ThuleanRegressor

__version__ = "0.4.1"

__all__ = [
    "APIError",
    "AuthenticationError",
    "ClientPrediction",
    "ContextHandle",
    "DEFAULT_BASE_URL",
    "NotFittedError",
    "Prediction",
    "RateLimitError",
    "TableError",
    "ThuleanClassifier",
    "ThuleanClient",
    "ThuleanError",
    "ThuleanRegressor",
    "__version__",
]
