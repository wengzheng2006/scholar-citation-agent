"""One input schema for local investigations in the terminal and the browser."""
import json
import re
from datetime import date, datetime
from pathlib import Path
from uuid import uuid4

from .review_priority import DEFAULT_PRIORITY, LABELS, effective_priority


ROOT = Path(__file__).resolve().parents[1]
TASKS = ROOT / "investigations"
FIELDS = [
    ("teacher.name", "学者姓名", "text"),
    ("teacher.institution", "所属机构", "text"),
    ("teacher.openalex_id", "OpenAlex ID", "text"),
    ("teacher.orcid", "ORCID", "text"),
    ("teacher.semantic_scholar_id", "Semantic Scholar ID", "text"),
    ("teacher.homepage_urls", "个人或学术主页（记录备查）", "list"),
    ("scope.representative_years", "代表作起止年份", "years"),
    ("scope.citing_from", "引用起始日期", "date"),
    ("scope.citing_to", "引用截止日期", "date"),
    ("scope.representative_count", "代表作数量", "int"),
    ("scope.representative_ids", "指定作品 ID（留空自动选篇）", "list"),
    ("sources.citation_indexes", "引用索引", "list"),
    ("sources.fulltext_routes", "全文来源优先顺序", "list"),
    ("positive_discovery.live_contexts", "补取 Semantic Scholar 语境", "yes|no"),
    ("positive_discovery.target_per_work", "每篇正向论文目标", "int"),
    ("positive_discovery.per_work", "同档核查批量（最多 3）", "int"),
    ("positive_discovery.paragraphs", "单篇核查段落上限", "int"),
    ("budget.max_http_requests", "HTTP 请求上限", "int"),
    ("budget.max_model_calls", "模型调用上限", "int"),
    ("budget.max_model_tokens", "Token 上限", "int"),
    ("budget.max_model_estimated_usd", "预估费用上限（美元）", "float"),
    ("focus.research_directions", "关键词（建议使用英文论文关键词）", "list"),
    ("focus.citation_types", "关注引用类型 ADOPT / EXTEND / PRAISE / RESOURCE_REUSE / IMPLEMENTED_INSPIRATION", "list"),
    ("focus.priority", "核查优先级（prestige 作者声望、keywords 关键词相关性、citation_types 引用类型）", "list"),
    ("focus.question", "重点问题", "text"),
]


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def template():
    from .survey import discovery_settings
    from .survey_sources import source_settings

    local = ROOT / "survey-kaiyu-3papers.json"
    year = date.today().year
    config = load(local) if local.is_file() else {
        "teacher": {"name": "俞凯", "openalex_id": "A5043098653"},
        "scope": {"representative_years": [year - 6, year], "representative_count": 1,
                  "citing_from": f"{year - 6}-01-01"},
        "sources": source_settings(),
        "positive_discovery": discovery_settings({"live_contexts": True, "target_per_work": 1}),
        "budget": {"max_http_requests": 150, "max_model_calls": 200,
                   "max_model_tokens": 500000, "max_model_estimated_usd": 1},
    }
    config["scope"]["citing_to"] = date.today().isoformat()
    config.pop("representative_rules", None)
    config.setdefault("focus", {}).setdefault("priority", DEFAULT_PRIORITY.copy())
    config["positive_discovery"]["per_work"] = 3
    return config


def defaults():
    config = template()
    result = {}
    for name, _, kind in FIELDS:
        section, key = name.split(".")
        v = config.get(section, {}).get(key, "")
        if isinstance(v, list):
            v = ", ".join(map(str, v))
        if isinstance(v, bool):
            v = "yes" if v else "no"
        result[name] = str(v)
    return result


def task_config(values):
    config = template()
    for name, label, kind in FIELDS:
        raw = values.get(name, "").strip()
        section, key = name.split(".")
        if not raw:
            if name in ("teacher.name", "scope.representative_years", "scope.citing_from", "scope.citing_to",
                        "sources.citation_indexes", "sources.fulltext_routes") or kind in ("int", "float") or "|" in kind:
                raise ValueError(f"请填写{label}")
            config.get(section, {}).pop(key, None)
            continue
        if "|" in kind and raw not in kind.split("|"):
            raise ValueError(f"{label}可选 {kind}")
        if kind in ("years", "list"):
            value = [v.strip() for v in re.split("[,，]", raw) if v.strip()]
            if kind == "years":
                value = list(map(int, value))
        elif kind == "int":
            value = int(raw)
        elif kind == "float":
            value = float(raw)
        elif kind == "yes|no":
            value = raw == "yes"
        else:
            value = raw
        config.setdefault(section, {})[key] = value
    scope = config["scope"]
    if scope.get("representative_ids"):
        scope["representative_count"] = len(scope["representative_ids"])
    # Older tasks may have requested four or more, but the scheduler has always capped batches at three.
    discovery = config["positive_discovery"]
    discovery["per_work"] = min(discovery["per_work"], 3)
    from .survey import validate_config
    return validate_config(config)


def create(values):
    config = task_config(values)
    task = TASKS / (datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid4().hex[:6])
    task.mkdir(parents=True)
    (task / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf8")
    return task


def find_task(name):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
        raise ValueError("任务编号无效")
    task = TASKS / name
    if not (task / "config.json").is_file() or not task.resolve().is_relative_to(TASKS.resolve()):
        raise ValueError("任务不存在")
    return task


def status(task):
    root = task / "output"
    def read(name):
        try:
            return load(root / name)
        except (OSError, ValueError):
            return {}
    state = read("pipeline.json")
    stage = state.get("current")
    current = state.get("status", "created")
    if current == "running" and not (root / ".pipeline.lock").exists():
        current = "interrupted"
    message = state.get("message")
    coverage = read("W-09/discovery/coverage.json") if "discovery" in state.get("completed", []) else {}
    contexts = read("W-09/discovery/context-sources.json")
    if current == "completed":
        from .context_retry import missing_context_works, retry_message
        pending = missing_context_works(coverage, contexts)
        if pending:
            current, stage, message = "paused", "discovery", retry_message(pending)
    progress = read("W-09/discovery/progress.json") if stage == "discovery" else {}
    selection = read("W-09/selection.json")
    return {"selection_warnings": selection.get("selection_warnings", []),
            "progress": progress, "id": task.name, "status": current, "stage": stage, "message": message,
            "keyword_analysis": read("W-09/keyword-analysis.json"),
            "partial_available": (root / "W-11-partial/report.html").is_file(),
            "report_available": (root / "W-11/report.html").is_file(),
            "completed": state.get("completed", []), "budget": read("call-budget.json"),
            "works": selection.get("representatives", []),
            "coverage": coverage, "contexts": contexts,
            "selected": read("W-11/positive-selection.json") if current == "completed" else {}}


def command(argv):
    if argv == ["tasks"]:
        for path in sorted(TASKS.glob("*/config.json"), reverse=True):
            row = status(path.parent)
            print(row["id"], row["status"], row["stage"] or "")
        return
    if argv[0] == "wizard":
        values = defaults()
        print("俞凯 · 定向引用调查  |  回车使用默认值，多项用逗号分隔，- 清空可选项")
        for name, label, kind in FIELDS:
            choices = f" ({kind})" if "|" in kind else ""
            v = input(f"{label}{choices} [{values[name]}]：").strip()
            if v:
                values[name] = "" if v == "-" else v
        task = create(values)
        focus = load(task / "config.json").get("focus", {})
        if focus.get("question") or focus.get("research_directions"):
            print("启动后系统将自动解析调查目标和关键词，最多额外调用一次模型。")
        order = effective_priority(focus)
        print("实际核查顺序", " → ".join(LABELS[k] for k in order))
        for k in ("keywords", "citation_types"):
            if k not in order:
                print(f"{LABELS[k]}未填写，暂不参与排序。")
        print("配置已保存", task / "config.json")
        print("续跑命令 python run.py resume", task.name)
        if input("立即联网运行并消耗预算？[y/N] ").strip().lower() not in ("y", "yes"):
            return
    elif len(argv) == 2:
        task = find_task(argv[1])
        if argv[0] == "status":
            print(json.dumps(status(task), indent=2, ensure_ascii=False))
            return
    else:
        raise ValueError("请提供任务编号")
    return ["all", "--config", str(task / "config.json"), "--output", str(task / "output")]
