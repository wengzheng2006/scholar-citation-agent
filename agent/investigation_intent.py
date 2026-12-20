"""Freeze task-level retrieval preferences without changing the supplied focus."""
import json
import re
import unicodedata
from collections import Counter
from functools import lru_cache
from pathlib import Path

from .llm.context import CitationClassifier, digest, dump
from .llm_config import model_config

PROMPT = Path(__file__).parent / "llm/investigation_intent.prompt.txt"
POLICY = "intent-v1"
GOALS = {"POSITIVE_CITATION": "综合正向引用", "METHOD_BORROWING": "方法借鉴",
         "METHOD_EXTENSION": "方法扩展", "RESOURCE_REUSE": "资源复用",
         "APPLICATION_TRANSFER": "应用扩展", "POSITIVE_EVALUATION": "正向评价"}
PATTERNS = {
    "APPLICATION_TRANSFER": r"迁移|跨领域|新场景|应用扩展|transfer to",
    "METHOD_EXTENSION": r"改进|扩展.*方法|方法扩展|enhance|improv|extend",
    "METHOD_BORROWING": r"借鉴|沿用|采用.*方法|方法.*采用|borrow|adopt|build on",
    "RESOURCE_REUSE": r"复用|数据集|语料库|训练|dataset|reuse|corpus",
    "POSITIVE_EVALUATION": r"肯定|正面评价|正向评价|赞扬|praise|positive evaluation",
}
SYNONYMS = (
    ("LLM", "LLMs", "large language model", "large language models", "大语言模型"),
    ("NLP", "natural language processing", "自然语言处理"),
    ("AI", "artificial intelligence", "人工智能"),
    ("deep learning", "深度学习"), ("machine learning", "机器学习"),
    ("ASR", "automatic speech recognition", "自动语音识别"),
    ("GNN", "graph neural network", "graph neural networks", "图神经网络"),
    ("text-to-SQL", "text2sql"), ("schema linking", "模式链接"), ("line graph", "线图"),
)
GENERIC = {"llm", "nlp", "ai", "machine learning", "deep learning", "model", "models", "模型",
           "dataset", "数据集", "neural network", "神经网络"}


def normalize(text):
    return re.sub(r"[\s‐‑‒–—−-]+", " ", unicodedata.normalize("NFKC", text).casefold()).strip()


@lru_cache(maxsize=1024)
def pattern(term):
    # CJK prose has no whitespace at word boundaries.
    left = r"(?<![a-z0-9_])" if re.match("[a-z0-9_]", term) else ""
    right = r"(?![a-z0-9_])" if re.search("[a-z0-9_]$", term) else ""
    return re.compile(left + re.escape(term) + right)


def contains(text, term):
    key = normalize(term)
    return bool(key and pattern(key).search(normalize(text)))


ALIASES = {normalize(word): group for group in SYNONYMS for word in group}


def decode(raw, item):
    if not isinstance(raw, str):
        raise ValueError("INVALID_JSON")
    data = json.loads(raw)
    if not isinstance(data, dict) or set(data) != {"kind", "keywords"} or data["kind"] not in tuple(GOALS):
        raise ValueError("INVALID_GOAL")
    rows = data["keywords"]
    if not isinstance(rows, list) or len(rows) != len(item["keywords"]):
        raise ValueError("KEYWORD_COUNT")
    for word, row in zip(item["keywords"], rows):
        if (not isinstance(row, dict) or set(row) != {"original", "category", "aliases", "reason"}
                or row["original"] != word or row["category"] not in ("CORE", "GENERAL")
                or not isinstance(row["reason"], str) or not 0 < len(row["reason"].strip()) <= 100
                or not isinstance(row["aliases"], list) or len(row["aliases"]) > 4
                or any(not isinstance(a, str) or not normalize(a) or len(a) > 100 for a in row["aliases"])):
            raise ValueError("INVALID_KEYWORD")
    return data


def interpret(focus, model_result=None):
    question = focus.get("question", "").strip()
    kinds = [k for k, regex in PATTERNS.items() if re.search(regex, question, re.I)]
    kind = kinds[0] if len(kinds) == 1 else "POSITIVE_CITATION"
    if model_result and question:
        kind = model_result["kind"]
    groups = []
    for i, original in enumerate(focus.get("research_directions", [])):
        row = model_result["keywords"][i] if model_result else None
        variants = [original, *ALIASES.get(normalize(original), ())]
        if row:
            variants.extend(row["aliases"])
        terms = {}
        for v in variants:
            if key := normalize(v):
                terms.setdefault(key, v.strip())
        direct = any(contains(question, term) for term in terms)
        if row:
            category, reason = row["category"], row["reason"]
        elif direct:
            category, reason = "CORE", "调查问题直接提及该概念"
        elif GENERIC.intersection(terms):
            category, reason = "GENERAL", "宽泛领域术语，仅提供辅助线索"
        else:
            category, reason = "CORE", "按用户指定的研究词处理"
        # A concept may occur as both an acronym and its expansion in the input.
        matches = [g for g in groups if any(normalize(v) in terms for v in g["terms"])]
        originals = []
        for group in matches:
            groups.remove(group)
            originals.extend(group["originals"])
            for v in group["terms"]:
                terms.setdefault(normalize(v), v)
            if group["category"] == "CORE":
                category, reason = "CORE", group["reason"]
        groups.append({"originals": [*originals, original], "terms": list(terms.values()),
                       "category": category, "reason": reason})
    return {"goal": {"id": "G1", "kind": kind, "label": GOALS[kind], "question": question},
            "groups": groups, "source": "model" if model_result else "rules"}


def save_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf8")
    temp.replace(path)


def valid_analysis(saved, item, fingerprint):
    """Check the merged concept groups before reusing a frozen task result."""
    if (not isinstance(saved, dict) or saved.get("input_sha256") != fingerprint
            or saved.get("policy") != POLICY or saved.get("source") not in ("model", "rules")
            or type(saved.get("fallback")) is not bool or not isinstance(saved.get("groups"), list)):
        return False
    goal = saved.get("goal")
    if (not isinstance(goal, dict) or goal.get("id") != "G1" or goal.get("question") != item["question"]
            or goal.get("kind") not in tuple(GOALS) or goal.get("label") != GOALS[goal["kind"]]):
        return False
    originals = []
    seen = set()
    for group in saved["groups"]:
        if (not isinstance(group, dict) or group.get("category") not in ("CORE", "GENERAL")
                or not isinstance(group.get("reason"), str) or not 0 < len(group["reason"].strip()) <= 100):
            return False
        for field in ("terms", "originals"):
            words = group.get(field)
            if not isinstance(words, list) or not words or any(not isinstance(w, str) or not normalize(w) for w in words):
                return False
        terms = {normalize(w) for w in group["terms"]}
        if seen.intersection(terms) or not all(normalize(w) in terms for w in group["originals"]):
            return False
        seen.update(terms)
        originals.extend(group["originals"])
    return Counter(originals) == Counter(item["keywords"])


def prepare(output, focus, budget):
    output.mkdir(parents=True, exist_ok=True)
    path = output / "keyword-analysis.json"
    item = {"question": focus.get("question", "").strip(), "keywords": focus.get("research_directions", []),
            "citation_types": focus.get("citation_types", [])}
    fingerprint = digest(dump([POLICY, model_config().identity, PROMPT.read_text(encoding="utf8"), item]))
    fallback = False
    if path.exists():
        try:
            saved = json.loads(path.read_bytes())
        except (json.JSONDecodeError, UnicodeDecodeError):
            saved = {}
        if valid_analysis(saved, item, fingerprint):
            save_json(output / "investigation-goals.json", [saved["goal"]])
            return saved
        # A previous rules fallback has no successful raw response to recover.
        # Rebuild it locally rather than repeating the failed model call.
        fallback = (isinstance(saved, dict) and saved.get("input_sha256") == fingerprint
                    and saved.get("source") == "rules" and saved.get("fallback") is True)
    result = None
    if not fallback and (item["keywords"] or item["question"]):
        classifier = CitationClassifier(output / "api-ledger.jsonl", cache=output / "intent-cache",
                                        prompt_path=PROMPT, input_validator=lambda _: None, decoder=decode,
                                        max_tokens=2048, max_attempts=1, budget=budget)
        try:
            result = classifier.classify(item, run_id="intent:" + fingerprint[:16])
        except (RuntimeError, ValueError, TypeError, AttributeError, KeyError, IndexError):
            # Transport, unsupported responses and missing credentials fall back.
            # BudgetExceeded is intentionally propagated to the pipeline.
            fallback = True
    analysis = {**interpret(focus, result), "input_sha256": fingerprint, "policy": POLICY,
                "fallback": fallback}
    if item["keywords"] or item["question"]:
        print("调查目标", analysis["goal"]["label"], "·", "模型解析" if result else "本地规则")
        for group in analysis["groups"]:
            print("核心词" if group["category"] == "CORE" else "通用词", " / ".join(group["terms"]))
    save_json(path, analysis)
    save_json(output / "investigation-goals.json", [analysis["goal"]])
    return analysis
