"""Verify model settings offline or send a single synthetic JSON request."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

from ..llm_config import get_api_key, model_config
from .context import CitationClassifier


def decode(raw, _):
    if json.loads(raw) != {"status": "ok"}:
        raise ValueError("UNEXPECTED_JSON")
    return True


def check(live=False):
    config = model_config()
    if config.key is not None:
        get_api_key(config)
    print(f"配置已读取，服务主机 {urlsplit(config.api).hostname}，模型 {config.model}")
    if config.rates is None:
        print("未配置单价，启用美元预算前需设置 LLM_INPUT_USD 和 LLM_OUTPUT_USD。")
    if not live:
        return
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        prompt = root / "prompt.txt"
        prompt.write_text('Return only this exact JSON object: {"status":"ok"}', encoding="utf8")
        client = CitationClassifier(root / "ledger.jsonl", prompt_path=prompt, max_tokens=128,
                                    max_attempts=1, input_validator=lambda _: None, decoder=decode)
        client.classify({"request": "JSON status"}, run_id="check")
        event = json.loads(client.ledger.read_bytes())
        print("接口可用，JSON 返回正确。")
        if event.get("estimate_peak_usd") is None:
            print("费用未知，请检查接口返回的 usage 和模型单价。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="发送一次测试请求，可能产生费用")
    try:
        check(parser.parse_args().live)
    except (ValueError, RuntimeError, OSError) as exc:
        parser.exit(1, f"模型检查失败，{exc}\n")
