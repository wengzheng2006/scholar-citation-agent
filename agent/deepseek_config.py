"""Backward-compatible entry point for older scripts."""

from .llm_config import ENV_FILE, get_api_key as resolve_key, model_config


def get_api_key() -> str:
    return resolve_key(model_config())
