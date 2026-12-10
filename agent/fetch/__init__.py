"""Shared HTTP GET client for academic data and full-text downloads."""

from .client import FetchClient, FetchError, FetchResponse

__all__ = ["FetchClient", "FetchError", "FetchResponse"]
