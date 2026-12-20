"""Configuration for OpenAI-compatible Chat Completions endpoints."""
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

from dotenv import dotenv_values

ENV_FILE = Path(__file__).resolve().parent.parent / ".env"
DEFAULT_API = "https://api.deepseek.com/chat/completions"
DEFAULT_MODEL = "deepseek-flash"
DEFAULT_RATES = {"input_hit": 0.006, "input_miss": 0.30, "output": 1.20}


@dataclass(frozen=True)
class ModelConfig:
    api: str = field(repr=False)
    model: str
    key: str | None = field(repr=False)
    rates: dict | None
    options: dict
    token_field: str
    timeout: float

    @property
    def identity(self):
        return [self.api, self.model, self.options, self.token_field]

    def validate_budget(self, rules):
        if self.rates is None and rules.get("max_model_estimated_usd") is not None:
            raise ValueError("已启用美元预算，请在 .env 设置每百万 Token 的 LLM_INPUT_USD 和 LLM_OUTPUT_USD，免费模型均填 0。")


def get_api_key(config):
    if not config.key:
        raise RuntimeError("请在 .env 或进程环境中设置 LLM_API_KEY。无鉴权的本地服务可设置 LLM_AUTH=none。")
    return config.key


def model_config():
    env = {**dotenv_values(ENV_FILE, interpolate=False), **os.environ}

    def read(name, default=""):
        return (env.get("LLM_" + name) or "").strip() or default

    base = read("BASE_URL", DEFAULT_API).rstrip("/")
    api = base if base.endswith("/chat/completions") else base + "/chat/completions"
    try:
        url = urlsplit(api)
        local = url.hostname in {"localhost", "127.0.0.1", "::1"}
        if (not url.hostname or url.username is not None or url.query or url.fragment
                or any(c.isspace() or c == "\\" for c in api) or url.port == 0
                or not (url.scheme == "https" or local and url.scheme == "http")):
            raise ValueError
    except ValueError:
        raise ValueError("LLM_BASE_URL 应为 HTTPS 地址或本机 HTTP 地址，不含认证信息、查询参数和片段。") from None

    deepseek = url.netloc.lower() == "api.deepseek.com"
    model = read("MODEL", DEFAULT_MODEL if deepseek else "")
    if not model:
        raise ValueError("自定义接口需要设置 LLM_MODEL。")
    auth = read("AUTH", "bearer").lower()
    if auth not in ("bearer", "none") or auth == "none" and not local:
        raise ValueError("LLM_AUTH 默认为 bearer，只有本机服务允许 none。")
    key = read("API_KEY")
    if not key and deepseek:
        key = (env.get("DEEPSEEK_API_KEY") or "").strip()
    try:
        timeout = float(read("TIMEOUT", "60"))
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError
    except ValueError:
        raise ValueError("LLM_TIMEOUT 须为正数（秒）。") from None

    def flag(name, default):
        value = read(name, str(default)).lower()
        if value not in ("true", "false"):
            raise ValueError(f"LLM_{name} 应为 true 或 false。")
        return value == "true"

    options = {}
    if flag("JSON_MODE", True):
        options["response_format"] = {"type": "json_object"}
    if flag("SEND_TEMPERATURE", True):
        options["temperature"] = 0
    if flag("DISABLE_THINKING", deepseek):
        options["thinking"] = {"type": "disabled"}
    token_field = read("TOKEN_FIELD", "max_tokens")
    if token_field not in ("max_tokens", "max_completion_tokens"):
        raise ValueError("LLM_TOKEN_FIELD 应为 max_tokens 或 max_completion_tokens。")

    rates = DEFAULT_RATES if deepseek and model == DEFAULT_MODEL else None
    prices = [read(k + "_USD") for k in ("INPUT", "OUTPUT", "CACHED_INPUT")]
    if any(prices):
        try:
            incoming, outgoing = map(float, prices[:2])
            cached = float(prices[2] or prices[0])
            if not all(math.isfinite(v) and v >= 0 for v in (incoming, outgoing, cached)):
                raise ValueError
        except ValueError:
            raise ValueError("请同时设置 LLM_INPUT_USD 和 LLM_OUTPUT_USD，所有单价须为非负有限数。") from None
        rates = {"input_hit": cached, "input_miss": incoming, "output": outgoing}
    return ModelConfig(api, model, None if auth == "none" else key, rates, options, token_field, timeout)
