"""Run from the project directory with ``python -m agent.fetch.demo``."""

import argparse
import json
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .client import FetchClient, FetchError


class DemoService(BaseHTTPRequestHandler):
    request_times = []
    statuses = (429, 503, 200)

    def do_GET(self):
        if self.path != "/data":
            self.send_error(404)
            return
        self.request_times.append(time.monotonic())
        status = self.statuses[len(self.request_times) - 1]
        self.send_response(status)
        if status == 429:
            self.send_header("Retry-After", "1")
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps({"status": status}).encode())

    def log_message(self, format, *args):
        pass


def run_demo(cache_dir: Path, ledger_path: Path) -> dict:
    DemoService.request_times.clear()
    with ThreadingHTTPServer(("127.0.0.1", 0), DemoService) as server:
        server_thread = threading.Thread(target=server.serve_forever, daemon=True)
        server_thread.start()
        try:
            base = f"http://127.0.0.1:{server.server_port}"
            client = FetchClient(cache_dir, ledger_path, min_interval=0.25, backoff=0.02)
            first = client.get(base + "/data")
            second = FetchClient(cache_dir, ledger_path).get(base + "/data")
            try:
                client.get(base + "/missing")
            except FetchError as error:
                assert error.status == 404
            else:
                raise AssertionError("404 was not raised")
        finally:
            server.shutdown()
            server_thread.join()

    events = [json.loads(line) for line in ledger_path.read_text(encoding="utf-8").splitlines()]
    statuses = [event["status"] for event in events if event["source"] == "network"]
    intervals = [second_time - first_time for first_time, second_time in
                 zip(DemoService.request_times, DemoService.request_times[1:])]
    assert statuses == [429, 503, 200, 404], statuses
    assert first.json() == second.json() == {"status": 200}
    assert not first.from_cache and second.from_cache
    assert len(DemoService.request_times) == 3
    assert intervals[0] >= 0.95 and intervals[1] >= 0.20, intervals
    assert len(events) == 5 and len({event["request_id"] for event in events}) == 3
    assert events[0]["retry_after_seconds"] == 1.0 and events[1]["retry_after_seconds"] == 0.04
    return {
        "logical_calls": 3,
        "network_attempts": len(statuses),
        "network_statuses": statuses,
        "cache_hits": 1,
        "network_attempts_on_second_get": 0,
        "intervals_on_data_seconds": [round(interval, 3) for interval in intervals],
        "ledger_rows": len(events),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("runs/W-02"))
    out_dir = parser.parse_args().out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out_dir) as temporary:
        workspace = Path(temporary)
        ledger = workspace / "ledger.jsonl"
        result = run_demo(workspace / "cache", ledger)
        ledger.replace(out_dir / "demo-ledger.jsonl")
    output = json.dumps(result, indent=2) + "\n"
    (out_dir / "demo-summary.json").write_text(output, encoding="utf-8")
    print(output, end="")


if __name__ == "__main__":
    main()
