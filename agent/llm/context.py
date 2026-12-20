"""OpenAI-compatible citation classification with exact-quote validation and an audit ledger."""

import argparse
import hashlib
import json
import re
import sqlite3
import time
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

import requests

from ..call_budget import BudgetExceeded
from ..llm_config import DEFAULT_API, DEFAULT_RATES, get_api_key, model_config
from ..parse.recheck import RECHECK_ACTIONS


PROMPT = Path(__file__).with_name("citation_v1.prompt.txt")
LABELS = {"IMPLEMENTED_INSPIRATION", "ADOPT", "EXTEND", "PRAISE", "RESOURCE_REUSE", "BASELINE", "BACKGROUND", "NEGATIVE", "INSPIRATION"}
ATTRIBUTIONS = {"ATTRIBUTED", "AMBIGUOUS", "UNRESOLVED"}
ACTIONS = {"NONE", *RECHECK_ACTIONS}
FIELDS = {"nature", "attribution", "evidence_quote", "confidence", "reason", "next_action"}


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def dump(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def append(path, value):
    with path.open("a", encoding="utf-8") as stream:
        stream.write(dump(value) + "\n")


def validate_input(item):
    if not isinstance(item, dict):
        raise ValueError("INPUT_NOT_OBJECT")
    for key in ("citing_title", "in_text_marker", "quote", "context"):
        if not isinstance(item.get(key), str) or not item[key].strip():
            raise ValueError(f"MISSING_{key.upper()}")
    if not isinstance(item.get("citing_abstract"), str):
        raise ValueError("INVALID_CITING_ABSTRACT")
    anchor = item.get("anchor")
    if not isinstance(anchor, dict) or not any(isinstance(val, str) and val.strip() for val in anchor.values()):
        raise ValueError("MISSING_ANCHOR")
    for key in ("ref_entries", "supplemental_context"):
        if not isinstance(item.get(key, []), list) or any(not isinstance(x, str) for x in item.get(key, [])):
            raise ValueError(f"INVALID_{key.upper()}")
    if "ref_entries" not in item:
        raise ValueError("MISSING_REF_ENTRIES")


def evidence_sources(item):
    return (item["quote"], item["context"], *item.get("supplemental_context", []))


def validate(raw, item):
    try:
        result = json.loads(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError("INVALID_JSON") from exc
    if not isinstance(result, dict) or result.keys() != FIELDS:
        raise ValueError("SCHEMA_FIELDS")
    nature, attribution = result["nature"], result["attribution"]
    if (not isinstance(nature, list) or any(not isinstance(label, str) or label not in LABELS for label in nature)
            or len(set(nature)) != len(nature)):
        raise ValueError("INVALID_NATURE")
    if not isinstance(attribution, str) or attribution not in ATTRIBUTIONS or (attribution != "ATTRIBUTED" and nature):
        raise ValueError("INVALID_ATTRIBUTION")
    action = result["next_action"]
    if not isinstance(action, str) or action not in ACTIONS or (attribution == "UNRESOLVED" and action == "NONE"):
        raise ValueError("INVALID_NEXT_ACTION")
    confidence = result["confidence"]
    if type(confidence) not in (int, float) or not 0 <= confidence <= 1:
        raise ValueError("INVALID_CONFIDENCE")
    if not isinstance(result["reason"], str) or not result["reason"].strip():
        raise ValueError("MISSING_REASON")
    quote = result["evidence_quote"]
    if not isinstance(quote, str) or not quote.strip() or not any(quote in source for source in evidence_sources(item)):
        raise ValueError("QUOTE_NOT_EXACT_SUBSTRING")
    return result


def estimate(usage, rates=DEFAULT_RATES):
    if rates is None or not isinstance(usage, dict) or not all(
            type(usage.get(k)) is int and usage[k] >= 0 for k in ("prompt_tokens", "completion_tokens")):
        return None
    details = usage.get("prompt_tokens_details")
    hit = usage.get("prompt_cache_hit_tokens", details.get("cached_tokens") if isinstance(details, dict) else 0)
    if type(hit) is not int or not 0 <= hit <= usage["prompt_tokens"]:
        hit = 0
    miss = usage["prompt_tokens"] - hit
    return round((hit * rates["input_hit"] + miss * rates["input_miss"]
                  + usage["completion_tokens"] * rates["output"]) / 1_000_000, 12)


class CitationClassifier:
    def __init__(self, ledger, *, cache=None, post=None, prompt_path=PROMPT, input_validator=validate_input,
                 decoder=validate, terminal_errors=(), budget=None, max_tokens=650, max_attempts=3):
        self.config = model_config()
        self.ledger = ledger
        self.cache = cache
        self.post = post if post is not None else requests.post
        self.prompt = prompt_path.read_text(encoding="utf-8")
        if "{{positive_criteria}}" in self.prompt:
            criteria = Path(__file__).with_name("positive_criteria.txt").read_text(encoding="utf8")
            self.prompt = self.prompt.replace("{{positive_criteria}}", criteria)
        self.version = self.prompt.splitlines()[0].split()[-1]
        self.prompt_sha256 = digest(self.prompt)
        self.input_validator = input_validator
        self.decoder = decoder
        self.terminal_errors = set(terminal_errors)
        self.raw_responses = None
        self.budget = budget
        self.max_tokens = max_tokens
        self.max_attempts = max_attempts

    def cached_response(self, request_hash, content=None):
        if self.cache is None:
            return None
        database = self.cache / "responses.sqlite3"
        if content is None and not database.is_file():
            return None
        # Earlier cache entries contain decoded objects, which may have a different schema.
        cache_key = digest(f"raw-response-v1\n{request_hash}")
        self.cache.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(database, timeout=15)) as conn, conn:
            conn.execute("CREATE TABLE IF NOT EXISTS responses (request_hash TEXT PRIMARY KEY, response TEXT NOT NULL)")
            if content is not None:
                conn.execute("INSERT OR IGNORE INTO responses VALUES (?, ?)", (cache_key, content))
            row = conn.execute("SELECT response FROM responses WHERE request_hash = ?", (cache_key,)).fetchone()
            return row[0] if row else None

    def decode_response(self, content, item, event):
        try:
            return self.decoder(content, item)
        except ValueError as exc:
            code = str(exc)
            if isinstance(exc, json.JSONDecodeError):
                code = "INVALID_JSON"
            elif not re.fullmatch(r"[A-Z][A-Z0-9_]*", code):
                code = "RESPONSE_VALIDATION_FAILED"
            event["validation_error"] = code
            raise ValueError(code) from exc
        finally:
            if self.raw_responses is not None:
                raw = {"run_id": event["run_id"], "attempt": event["attempt"],
                       "response_id": event.get("response_id"), "model": event.get("actual_model"), "content": content}
                if "validation_error" in event:
                    raw["validation_error"] = event["validation_error"]
                append(self.raw_responses, raw)

    def decode_cached(self, content, item, ledger):
        event = {**ledger, "estimate_peak_usd": 0, "attempt": 0, "outcome": "LOCAL_CACHE_HIT"}
        try:
            return self.decode_response(content, item, event)
        finally:
            event["outcome"] = event.get("validation_error", event["outcome"])
            append(self.ledger, event)

    def classify(self, item, *, run_id):
        self.input_validator(item)
        user = dump(item)
        config = self.config
        payload = {"model": config.model, **config.options, config.token_field: self.max_tokens,
                   "messages": [{"role": "system", "content": self.prompt}, {"role": "user", "content": user}]}
        request_hash = digest(dump(payload if config.api == DEFAULT_API else [config.api, payload]))
        ledger = {"run_id": run_id, "request_sha256": request_hash, "prompt_version": self.version,
                  "prompt_sha256": self.prompt_sha256, "requested_model": config.model,
                  "endpoint_sha256": digest(config.api), "temperature": payload.get("temperature"),
                  "rates_per_million": config.rates}
        cached = self.cached_response(request_hash)
        if cached is not None:
            return self.decode_cached(cached, item, ledger)
        if self.budget is not None:
            config.validate_budget(self.budget.rules)
        headers = {} if config.key is None else {"Authorization": "Bearer " + get_api_key(config)}
        failure = None
        for attempt in range(1, self.max_attempts + 1):
            request = {**payload, "messages": list(payload["messages"])}
            if failure in {"INVALID_JSON", "QUOTE_NOT_EXACT_SUBSTRING", "SCHEMA_FIELDS", "INVALID_NATURE",
                           "INVALID_ATTRIBUTION", "INVALID_CONFIDENCE", "INVALID_NEXT_ACTION", "MISSING_REASON"}:
                request["messages"].append({"role": "user", "content":
                    f"校验失败 {failure}。重新生成完整 JSON，短引必须从输入原文逐字符复制。"})
            event = {**ledger, "attempt": attempt, "sent_sha256": digest(dump(request)),
                     "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
            begin = time.monotonic()
            result = None
            retryable = True
            if self.budget is not None:
                self.budget.before_model()
            try:
                response = self.post(config.api, json=request, headers=headers, timeout=(10, config.timeout), allow_redirects=False)
                event["http_status"] = response.status_code
                if response.status_code != 200:
                    failure = f"HTTP_{response.status_code}"
                    retryable = response.status_code in {408, 429, 500, 502, 503, 504}
                else:
                    body = response.json()
                    if not isinstance(body, dict):
                        raise ValueError("INVALID_API_RESPONSE")
                    event.update(response_id=body.get("id"), actual_model=body.get("model"),
                                 system_fingerprint=body.get("system_fingerprint"), usage=body.get("usage"))
                    event["estimate_peak_usd"] = estimate(body.get("usage"), config.rates)
                    if self.budget is not None:
                        self.budget.observe_model(body.get("usage"), event["estimate_peak_usd"])
                    choices = body.get("choices")
                    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
                        raise ValueError("INVALID_API_RESPONSE")
                    choice = choices[0]
                    event["finish_reason"] = choice.get("finish_reason")
                    message = choice.get("message")
                    if not isinstance(message, dict) or not isinstance(message.get("content"), str):
                        raise ValueError("INVALID_API_RESPONSE")
                    content = message["content"]
                    if "response_format" not in config.options:
                        fence = re.fullmatch(r"\s*```(?:json)?\s*(.*?)\s*```\s*", content, re.I | re.S)
                        if fence:
                            content = fence[1]
                    result = self.decode_response(content, item, event)
                    failure = None
            except BudgetExceeded:
                event.update(outcome="MISSING_USAGE", elapsed_s=round(time.monotonic() - begin, 4))
                append(self.ledger, event)
                raise
            except requests.RequestException:
                failure = "TRANSPORT_FAILURE"
            except ValueError:
                failure = event.get("validation_error", "INVALID_API_RESPONSE")
                retryable = failure not in self.terminal_errors
            event.update(outcome=failure or "VALID", elapsed_s=round(time.monotonic() - begin, 4))
            append(self.ledger, event)
            if result is not None:
                if self.cache is not None:
                    cached = self.cached_response(request_hash, content)
                    if cached != content:
                        return self.decode_cached(cached, item, ledger)
                return result
            if not retryable:
                break
            if attempt < self.max_attempts:
                time.sleep(attempt)
        raise RuntimeError(failure or "CLASSIFICATION_FAILED")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("inputs", type=Path, help="JSONL with one item per citation")
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    results = args.output / "results.jsonl"
    if results.exists():
        cli.error("Use a new output directory")
    classifier = CitationClassifier(args.output / "api-ledger.jsonl", cache=args.output / "cache")
    for number, line in enumerate(args.inputs.read_text(encoding="utf-8").splitlines(), 1):
        result = classifier.classify(json.loads(line), run_id=str(number))
        append(results, {"id": number, "result": result})


if __name__ == "__main__":
    main()
