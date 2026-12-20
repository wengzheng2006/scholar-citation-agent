"""Track and enforce the call budget for a configured survey."""

import json
import math
import re
import time
from threading import Lock
from urllib.parse import urlsplit


LIMITS = {
    "max_http_requests", "max_http_requests_by_host", "host_min_interval_seconds",
    "max_model_calls", "max_model_tokens", "max_model_estimated_usd",
}


def validate_budget(rules):
    if not isinstance(rules, dict) or rules.keys() - LIMITS:
        raise ValueError("budget 须为对象，只能包含支持的调用上限和主机间隔。")
    for name, value in rules.items():
        if name in ("max_http_requests_by_host", "host_min_interval_seconds"):
            if not isinstance(value, dict):
                raise ValueError(f"budget.{name} 须按主机名配置。")
            for host, setting in value.items():
                integer = name == "max_http_requests_by_host"
                if not re.fullmatch(r"[a-z0-9][a-z0-9.-]*", host) or not valid_number(setting, integer):
                    raise ValueError(f"budget.{name} 含无效的主机名或数值。")
        elif value is not None and not valid_number(value, name != "max_model_estimated_usd"):
            raise ValueError(f"budget.{name} 须为非负数或 null。")


def valid_number(value, integer):
    return (type(value) is int and value >= 0) or (
        not integer and type(value) is float and math.isfinite(value) and value >= 0)


class BudgetExceeded(Exception):
    """Pause a stage before its next network attempt."""


class CallBudget:
    def __init__(self, path, rules, *, work=None):
        validate_budget(rules)
        self.path = path
        self.rules = rules
        self.lock = Lock()
        self.blocked = None
        self.usage = {"http_requests": 0, "http_by_host": {}, "model_calls": 0,
                      "model_reported_tokens": 0, "model_estimated_usd": 0,
                      "model_calls_with_usage": 0}
        if path.is_file():
            self.usage.update(json.loads(path.read_bytes())["usage"])
        elif work is not None:
            self.import_ledgers(work)
        self.save()

    def import_ledgers(self, work):
        fetch = work / "fetch-ledger.jsonl"
        model = work / "api-ledger.jsonl"
        if fetch.is_file():
            for line in fetch.read_bytes().splitlines():
                row = json.loads(line)
                if row.get("source") == "network":
                    host = urlsplit(row["url"]).hostname
                    by_host = self.usage["http_by_host"]
                    by_host[host] = by_host.get(host, 0) + 1
                    self.usage["http_requests"] += 1
        if model.is_file():
            for line in model.read_bytes().splitlines():
                row = json.loads(line)
                if row.get("attempt", 0) > 0:
                    self.usage["model_calls"] += 1
                    self.add_model_usage(row.get("usage"), row.get("estimate_peak_usd"))

    def save(self, paused=None):
        data = {"limits": self.rules, "usage": self.usage, "paused": paused or self.blocked}
        temp = self.path.with_suffix(".tmp")
        temp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        for retry in range(5):
            try:
                temp.replace(self.path)
                break
            except PermissionError:
                if retry == 4:
                    raise
                time.sleep(0.05 * (retry + 1))

    def check(self, name, used, limit, *, host=None):
        if limit is not None and used >= limit:
            self.blocked = {"limit": name, "host": host, "used": used, "maximum": limit}
            self.save(self.blocked)
            label = f"{name}.{host}" if host else name
            raise BudgetExceeded(f"已达到调用预算 {label}（{used}/{limit}）。调整配置中的 budget 后可用同一输出目录续跑。")

    def check_pause(self):
        if self.path.parent.name == "output" and (self.path.parent.parent / "pause").exists():
            raise BudgetExceeded("用户已请求暂停，已保留检查点。")

    def before_http(self, host):
        self.check_pause()
        with self.lock:
            by_host = self.usage["http_by_host"]
            calls = by_host.get(host, 0)
            self.check("max_http_requests", self.usage["http_requests"], self.rules.get("max_http_requests"))
            self.check("max_http_requests_by_host", calls, self.rules.get("max_http_requests_by_host", {}).get(host),
                       host=host)
            self.usage["http_requests"] += 1
            by_host[host] = calls + 1
            self.save()

    def before_model(self):
        self.check_pause()
        with self.lock:
            if self.blocked and self.blocked.get("limit") == "missing_usage":
                raise BudgetExceeded(self.blocked["message"])
            for limit, key in (("max_model_calls", "model_calls"), ("max_model_tokens", "model_reported_tokens"),
                               ("max_model_estimated_usd", "model_estimated_usd")):
                self.check(limit, self.usage[key], self.rules.get(limit))
            self.usage["model_calls"] += 1
            self.save()

    def add_model_usage(self, usage, estimate):
        if not isinstance(usage, dict):
            return
        total = usage.get("total_tokens")
        if total is None and all(type(usage.get(key)) is int for key in ("prompt_tokens", "completion_tokens")):
            total = usage["prompt_tokens"] + usage["completion_tokens"]
        if type(total) is not int or total < 0:
            return
        self.usage["model_reported_tokens"] += total
        self.usage["model_calls_with_usage"] += 1
        if estimate is not None:
            self.usage["model_estimated_usd"] = round(self.usage["model_estimated_usd"] + estimate, 12)

    def observe_model(self, usage, estimate):
        with self.lock:
            previous = self.usage["model_calls_with_usage"]
            self.add_model_usage(usage, estimate)
            if ((self.rules.get("max_model_tokens") is not None and self.usage["model_calls_with_usage"] == previous)
                    or (self.rules.get("max_model_estimated_usd") is not None and estimate is None)):
                message = "模型未返回预算所需的 Token 用量，请检查接口的 usage 字段。"
                self.blocked = {"limit": "missing_usage", "message": message}
                self.save()
                raise BudgetExceeded(message)
            self.save()

    def intervals(self, defaults):
        return {**defaults, **self.rules.get("host_min_interval_seconds", {})}
