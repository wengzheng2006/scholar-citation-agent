"""Read the DeepSeek credential from the process environment."""

import os
from pathlib import Path

from dotenv import load_dotenv


ENV_FILE = Path(__file__).resolve().parent.parent / ".env"


def get_api_key() -> str:
    load_dotenv(ENV_FILE, override=False, interpolate=False)
    api_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("请在项目 .env 或进程环境中设置 DEEPSEEK_API_KEY。")
    return api_key
