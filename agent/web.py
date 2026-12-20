"""Local investigation console. Never expose the workspace as a static directory."""
import asyncio
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .tasks import FIELDS, ROOT, TASKS, create, defaults, find_task, load, status, task_config

app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])
workers = {}
lock = Lock()

# The CLI still accepts these fields. Browser-created tasks use fixed defaults,
# including when an older client submits the previous form.
WEB_DEFAULTS = {
    "positive_discovery.live_contexts": "yes",
    "positive_discovery.per_work": "3",
    "positive_discovery.paragraphs": "5",
}


@app.middleware("http")
async def local_only(request: Request, call_next):
    if request.method != "GET" and (request.headers.get("x-investigation") != "local" or
            request.headers.get("origin", str(request.base_url).rstrip("/")) != str(request.base_url).rstrip("/")):
        return JSONResponse({"detail": "仅接受本机页面操作"}, status_code=403)
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Cache-Control"] = "no-store"
    return response


@app.exception_handler(ValueError)
async def invalid(request, error):
    return JSONResponse({"detail": str(error)}, status_code=400)


@app.get("/api/form")
def form():
    fields = [field for field in FIELDS if field[0] not in WEB_DEFAULTS]
    values = defaults()
    return {"fields": fields, "values": {key: values[key] for key, _, _ in fields}}


def snapshot(task):
    result = status(task)
    result["config"] = load(task / "config.json")
    process = workers.get(task.name)
    if process and process.poll() is None:
        result["status"] = "pausing" if (task / "pause").exists() else "running"
    elif process and process.returncode and result["status"] in ("ready", "created"):
        result.update(status="failed", message="启动失败，请检查任务目录内的 run.log")
    return result


@app.get("/api/tasks")
def history():
    return [snapshot(path.parent) for path in sorted(TASKS.glob("*/config.json"), reverse=True)]


@app.post("/api/tasks")
def new(values: dict[str, str]):
    return snapshot(create({**values, **WEB_DEFAULTS}))


@app.post("/api/representatives/preview")
def preview_works(values: dict[str, str]):
    from .call_budget import BudgetExceeded, CallBudget
    from .fetch import FetchError
    from .representative_selection import citation_filter, gold_order, recommend, work_id
    from .survey import catalog, resolve_teacher, survey_index

    config = task_config({**values, **WEB_DEFAULTS})
    scope, focus = config["scope"], config.get("focus", {})
    indexes = config["sources"]["citation_indexes"]
    discovery = config["positive_discovery"]
    # Only index metadata. The model and investigation are started after confirmation.
    try:
        with TemporaryDirectory(prefix="scholar-preview-") as directory:
            root = Path(directory)
            budget = CallBudget(root / "budget.json", config["budget"])
            index = survey_index(root, budget)
            teacher = resolve_teacher(index, config["teacher"])
            works = catalog(index, teacher, scope, focus, None)

            estimates_unavailable = False

            def estimate(work):
                nonlocal estimates_unavailable
                if estimates_unavailable:
                    return None
                try:
                    data = index.get("works", "count-" + work_id(work), filter=citation_filter(work, scope),
                                     select="id", per_page=1)
                    return data["meta"]["count"]
                except (FetchError, BudgetExceeded):
                    # Keep the verified catalog usable when the optional count endpoint is unavailable.
                    estimates_unavailable = True
                    return None

            gold = []
            if not scope.get("representative_ids") and not focus.get("research_directions"):
                gold = gold_order(works, teacher["openalex_id"], only_gold=True)
            picks, warnings = recommend(works, scope, focus, discovery, preview_gold=gold,
                                        probe=estimate if "openalex" in indexes else None,
                                        openalex_only=indexes == ["openalex"], teacher_id=teacher["openalex_id"])
            if estimates_unavailable:
                warnings.append("索引请求受限，部分作品缺少区间估算，请核对后再确认。")
    except BudgetExceeded as exc:
        raise ValueError("预览达到 HTTP 请求上限，请调整预算后重试。") from exc
    except (FetchError, OSError, KeyError) as exc:
        raise HTTPException(502, "无法取得完整的索引数据，请稍后重试。") from exc

    items = []
    for w in works:
        items.append({"id": work_id(w), "title": w["display_name"], "date": w["publication_date"],
                      "versions": [v.rsplit("/", 1)[-1] for v in w["version_work_ids"]],
                      "citations": w.get("cited_by_count"), "estimate": w.get("in_scope"),
                      "hits": [h["concept"] for h in w.get("topic_hits", [])],
                      "named": w["named"], "open": w["oa_hint"]})
    manual = bool(scope.get("representative_ids"))
    keywords = bool(focus.get("research_directions"))
    if keywords and not manual:
        # Only reorder matches already selected by the keyword filter.
        picks = gold_order(picks, teacher["openalex_id"])
    selection = [work_id(w) for w in picks]
    pinned = selection if keywords else [work_id(w) for w in picks if w in gold]
    if manual:
        pinned = []
    rank = {key: i for i, key in enumerate(pinned)}
    items.sort(key=lambda item: rank.get(item["id"], len(rank)))
    return {"items": items, "selection": selection, "warnings": warnings,
            "pinned": pinned, "manual": manual, "requests": budget.usage["http_requests"]}


def evidence_rows(task):
    path = (task / "output/W-11/evidence-appendix.jsonl").resolve()
    if not path.is_relative_to(task.resolve()) or not path.is_file():
        raise HTTPException(404, "未找到证据附录")
    with path.open(encoding="utf8") as stream:
        for line in stream:
            if line.strip():
                row = json.loads(line)
                if row.get("line") == "DIRECTED_DISCOVERY":
                    yield row


@app.get("/api/tasks/{name}/evidence")
def evidence_list(name: str):
    from .report.trace import preview
    from .report.survey_evidence import web_link

    results = {}
    for row in evidence_rows(find_task(name)):
        details = row.get("details", {})
        item = {key: row.get(key) for key in ("id", "quote", "nature", "reason", "citing_work", "cited_work",
                                             "reference", "display_location", "location")}
        item.update(parts=preview(row), teacher=bool(details.get("teacher_openalex_id")),
                    url=web_link(row.get("source_url")), version=details.get("version_read"),
                    format=details.get("source_format") or "PDF", digest=details.get("source_sha256"))
        results[row["id"]] = item
    return results


@app.get("/api/tasks/{name}/evidence/{eid}")
def evidence_trace(name: str, eid: str):
    from .report.trace import trace

    task = find_task(name)
    for row in evidence_rows(task):
        if row["id"] == eid:
            work = (task / "output/W-09").resolve()
            if not work.is_relative_to(task.resolve()):
                raise HTTPException(404)
            return trace(work, row)
    raise HTTPException(404, "未找到该条证据")


@app.get("/api/tasks/{name}/events")
async def events(name: str):
    task = find_task(name)
    async def stream():
        previous = None
        while True:
            data = json.dumps(await asyncio.to_thread(snapshot, task), ensure_ascii=False)
            if data != previous:
                previous = data
                yield f"data: {data}\n\n"
            await asyncio.sleep(2)
    return StreamingResponse(stream(), media_type="text/event-stream")


@app.post("/api/tasks/{name}/start")
def start(name: str, limits: dict[str, str]):
    task = find_task(name)
    with lock:
        if snapshot(task)["status"] in ("running", "pausing", "completed") or (task / "output/.pipeline.lock").exists():
            raise HTTPException(409, "该任务正在运行、已锁定或已完成")
        if limits:
            from .survey import validate_config
            config = load(task / "config.json")
            for key, value in limits.items():
                if key not in {"max_http_requests", "max_model_calls", "max_model_tokens", "max_model_estimated_usd"}:
                    raise ValueError("预算字段无效")
                config["budget"][key] = float(value) if key.endswith("usd") else int(value)
            validate_config(config)
            temp = task / "config.tmp"
            temp.write_text(json.dumps(config, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")
            temp.replace(task / "config.json")
        with (task / "run.log").open("ab") as log:
            workers[name] = subprocess.Popen([sys.executable, "-u", "-X", "utf8", "run.py", "resume", name],
                cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    return snapshot(task)


@app.post("/api/tasks/{name}/partial-report")
def partial_report(name: str):
    from .report.partial import generate

    task = find_task(name)
    with lock:
        if snapshot(task)["status"] not in {"paused", "interrupted", "failed", "ready"}:
            raise HTTPException(409, "请等待调查暂停后再生成阶段报告。")
        try:
            generate(task / "output")
        except (OSError, KeyError, RuntimeError) as exc:
            raise HTTPException(409, "现有材料无法生成阶段报告，请检查断点和证据文件。") from exc
    return snapshot(task)


@app.post("/api/tasks/{name}/pause")
def pause(name: str):
    task = find_task(name)
    if snapshot(task)["status"] != "running":
        raise HTTPException(409, "任务未运行")
    (task / "pause").touch()
    return snapshot(task)


@app.get("/files/{name}/{path:path}")
def file(name: str, path: str):
    root = (find_task(name) / "output").resolve()
    target = (root / path).resolve()
    if (not root.is_relative_to(TASKS.resolve()) or not target.is_relative_to(root) or not target.is_file() or
            (target.suffix not in {".html", ".csv", ".jsonl", ".json", ".pdf"} and not (
                (target.relative_to(root).parts[:-1] == ("W-09", "discovery", "texts")
                 and target.name.endswith((".xml.txt", ".html.txt")))
                or (target.relative_to(root).parts[:-1] == ("prominence", "honor-web-pages")
                    and target.name.endswith(".html.txt")))) or
            target.relative_to(root).parts[0] not in {"W-09", "W-11", "W-11-partial", "prominence", "call-budget.json"}):
        raise HTTPException(404)
    if any(part.endswith("cache") for part in target.relative_to(root).parts) or any(
            term in target.name for term in ("ledger", "model-raw", "writing-raw")):
        raise HTTPException(404)
    return FileResponse(target, headers={"Content-Security-Policy": "default-src 'none'; style-src 'unsafe-inline'"})


app.mount("/", StaticFiles(directory=ROOT / "frontend/dist", html=True))
