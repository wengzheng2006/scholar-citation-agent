"""Resolve the scholar, select works and index all eligible citations."""

import json
import os
import re
from collections import defaultdict
from datetime import date
from pathlib import Path
from urllib.parse import urlencode, urlsplit

from .llm.review_queue import POSITIVE
from .representative_selection import citation_filter, rank, recommend, work_id


REPRESENTATIVE_SELECTION_POLICY = "openalex-feasible-topic-v3"


def validate_fields(obj, required, optional, label):
    if not isinstance(obj, dict):
        raise ValueError(f"{label} 必须是 JSON 对象。")
    missing = set(required) - obj.keys()
    unknown = obj.keys() - set(required) - set(optional)
    if missing or unknown:
        raise ValueError(f"{label} 的缺失字段: {sorted(missing)}。未知字段: {sorted(unknown)}。")


def identifier(value, pattern, label):
    if not isinstance(value, str) or not re.fullmatch(pattern, value.strip().rstrip("/").rsplit("/", 1)[-1], re.I):
        raise ValueError(f"{label} 格式无效。")
    return value.strip().rstrip("/").rsplit("/", 1)[-1].upper()


def discovery_settings(settings):
    validate_fields(settings, (), ("per_work", "paragraphs", "live_contexts", "target_per_work", "target_overrides",
                                   "backfill_limits"),
                    "positive_discovery")
    for key, default in (("per_work", 3), ("paragraphs", 5), ("target_per_work", 5)):
        value = settings.setdefault(key, default)
        if type(value) is not int or value < 1:
            raise ValueError(f"positive_discovery.{key} 须为正整数。")
    if type(settings.setdefault("live_contexts", False)) is not bool:
        raise ValueError("positive_discovery.live_contexts 须为 true 或 false。")
    overrides = settings.setdefault("target_overrides", {})
    if (not isinstance(overrides, dict)
            or any(not re.fullmatch(r"W[1-9]\d*", key) or type(value) is not int or value < 1
                   for key, value in overrides.items())):
        raise ValueError("positive_discovery.target_overrides 须以 OpenAlex 作品 ID 指定正整数配额。")
    # Legacy survey configurations remain readable, with no way to bypass screening.
    settings.pop("backfill_limits", None)
    return settings


def read_config(path):
    return validate_config(json.loads(path.read_text(encoding="utf-8-sig")))


def validate_config(config):
    from .call_budget import validate_budget
    from .survey_sources import source_settings

    validate_fields(config, ("teacher", "scope"), ("sources", "budget", "focus", "representative_rules", "positive_discovery"), "调查配置")
    discovery_settings(config.setdefault("positive_discovery", {"live_contexts": True}))
    if "sources" in config:
        config["sources"] = source_settings(config["sources"])
    if not config["positive_discovery"]["live_contexts"] and "semantic_scholar" not in config.get("sources", {}).get("citation_indexes", []):
        raise ValueError("请启用 Semantic Scholar 语境或索引，否则没有片段可供初筛")
    validate_budget(config.get("budget", {}))
    focus = config.get("focus", {})
    validate_fields(focus, (), ("research_directions", "citation_types", "question", "priority"), "关注方向")
    for key in ("research_directions", "citation_types"):
        values = focus.get(key, [])
        if not isinstance(values, list) or any(not isinstance(v, str) or not v.strip() for v in values):
            raise ValueError(f"{key} 应为非空文本列表")
    if set(focus.get("citation_types", [])) - POSITIVE:
        raise ValueError("重点用途无效")
    if not isinstance(focus.get("question", ""), str):
        raise ValueError("重点问题应为文本")
    from .review_priority import effective_priority
    effective_priority(focus)
    from .investigation_intent import normalize
    if any(not normalize(word) for word in focus.get("research_directions", [])):
        raise ValueError("请填写有效关键词")
    # Accept legacy task files without using their retired sort option.
    validate_fields(config.get("representative_rules", {}), (), ("sort_by",), "历史代表作规则")
    teacher, scope = config["teacher"], config["scope"]
    patterns = {"openalex_id": r"A[1-9]\d*", "orcid": r"\d{4}-\d{4}-\d{4}-\d{3}[\dX]",
                "semantic_scholar_id": r"[1-9]\d*"}
    validate_fields(teacher, ("name",), ("institution", "homepage_urls", *patterns), "teacher")
    for key in ("name", "institution"):
        if key in teacher:
            if not isinstance(teacher[key], str) or not teacher[key].strip():
                raise ValueError(f"teacher.{key} 必须是非空文本。")
            teacher[key] = teacher[key].strip()
    urls = teacher.get("homepage_urls", [])
    if not isinstance(urls, list) or any(not isinstance(u, str) or urlsplit(u).scheme not in ("http", "https")
                                         or not urlsplit(u).hostname or urlsplit(u).username for u in urls):
        raise ValueError("主页须为 http(s) 链接列表")
    if teacher["name"] not in ("俞凯", "Kai Yu") or ("openalex_id" in teacher and identifier(teacher["openalex_id"], patterns["openalex_id"], "OpenAlex") != "A5043098653"):
        raise ValueError("当前调查仅支持俞凯 A5043098653")
    if teacher.get("institution") or urls or patterns.keys() & teacher.keys():
        teacher.setdefault("openalex_id", "A5043098653")
    if not patterns.keys() & teacher.keys():
        raise ValueError("teacher 至少需要一种标识：openalex_id、orcid 或 semantic_scholar_id。")
    for key, pattern in patterns.items():
        if key in teacher:
            teacher[key] = identifier(teacher[key], pattern, f"teacher.{key}")

    validate_fields(scope, ("representative_years", "citing_to"),
                    ("citing_from", "representative_count", "representative_ids"), "scope")
    years = scope["representative_years"]
    if (not isinstance(years, list) or len(years) != 2 or any(type(y) is not int for y in years)
            or not 1 <= years[0] <= years[1] <= 9999):
        raise ValueError("scope.representative_years 必须是 [起始年, 结束年]。")
    for key in ("citing_from", "citing_to"):
        if key in scope:
            value = scope[key]
            if not isinstance(value, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
                raise ValueError(f"scope.{key} 格式须为 YYYY-MM-DD。")
            date.fromisoformat(value)
    if scope.get("citing_from", "") > scope["citing_to"]:
        raise ValueError("scope.citing_from 不可晚于 citing_to。")
    if "representative_ids" in scope:
        ids = scope["representative_ids"]
        if not isinstance(ids, list) or not ids:
            raise ValueError("scope.representative_ids 必须是非空的 OpenAlex 作品 ID 列表。")
        ids = [identifier(work, r"W[1-9]\d*", "scope.representative_ids") for work in ids]
        if len(set(ids)) != len(ids) or scope.get("representative_count", len(ids)) != len(ids):
            raise ValueError("代表作 ID 不可重复，representative_count 须与 ID 数量一致。")
        scope["representative_ids"] = ids
        scope["representative_count"] = len(ids)
    count = scope.setdefault("representative_count", 3)
    if type(count) is not int or not 1 <= count <= 30:
        raise ValueError("代表作数量须为 1 至 30 的整数。")
    return config


def snapshot(client, path, url, *, headers=None, validate=None):
    if path.is_file():
        try:
            data = json.loads(path.read_bytes())
            if not validate or validate(data):
                return data
        except ValueError:
            pass
    response = client.get(url, headers=headers)
    for attempt in range(2):
        try:
            data = json.loads(response.body)
            if not validate or validate(data):
                break
        except ValueError:
            pass
        if attempt or not response.from_cache:
            from .fetch import FetchError
            raise FetchError(url, "INVALID_RESPONSE")
        response = client.get(url, headers=headers, cache=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(".tmp")
    pending.write_bytes(response.body)
    pending.replace(path)
    return data


class OpenAlex:
    def __init__(self, client, directory):
        from dotenv import dotenv_values

        self.client = client
        self.directory = directory
        key = os.environ.get("OPENALEX_API_KEY")
        if key is None:
            env = dotenv_values(Path(__file__).resolve().parents[1] / ".env", interpolate=False)
            key = env.get("OPENALEX_API_KEY")
        self.key = (key or "").strip()

    def get(self, route, filename, **params):
        from .fetch import FetchError

        headers = {"Authorization": f"Bearer {self.key}"} if self.key else None
        query = "?" + urlencode(params) if params else ""
        try:
            return snapshot(self.client, self.directory / f"{filename}.json", f"https://api.openalex.org/{route}{query}",
                            headers=headers)
        except FetchError as exc:
            if exc.status == 429 and not self.key:
                raise FetchError(f"https://api.openalex.org/{route}",
                                 "匿名请求受限，可设置 OPENALEX_API_KEY 后重试", exc.status) from exc
            raise

    def works(self, name, filters, *, fields=None):
        rows, coverage = self.collect_works(name, filters, fields=fields)
        if coverage["status"] != "COMPLETE":
            count = coverage["reported_total"]
            received = f"{len(rows)}/{count}" if count is not None else str(len(rows))
            raise ValueError(f"OpenAlex {name} 分页未完成（已取得 {received} 条）：{coverage['reason']}。")
        return rows

    def collect_works(self, name, filters, *, fields=None, partial=False):
        from .batch_sources import FIELDS
        from .call_budget import BudgetExceeded
        from .fetch import FetchError

        rows, cursors, snapshots = {}, set(), []
        reported_total = None
        failure = {}
        page, cursor = 1, "*"
        scheme = "cursor" if self.key else "page"
        while True:
            paging = {"cursor": cursor} if self.key else {"page": page}
            filename = f"{name}-{scheme}-{page}"
            try:
                result = self.get("works", filename, filter=filters, select=fields or FIELDS,
                                  per_page=100, sort="publication_date:desc", **paging)
            except FetchError as exc:
                failure = {"reason": exc.reason, "http": exc.status}
                break
            except BudgetExceeded as exc:
                if not partial:
                    raise
                failure = {"reason": str(exc)}
                break
            snapshots.append(f"{filename}.json")
            reported_total = result["meta"]["count"]
            data = result["results"]
            rows.update((work["id"], work) for work in data)
            if len(rows) >= reported_total:
                break
            if not data:
                failure = {"reason": "未取满索引声明的记录数时返回空页"}
                break
            if self.key:
                cursors.add(cursor)
                cursor = result["meta"].get("next_cursor")
                if not cursor:
                    failure = {"reason": "未取满索引声明的记录数时缺少下一页游标"}
                    break
                if cursor in cursors:
                    failure = {"reason": "返回了重复的分页游标"}
                    break
            elif page == 100:
                failure = {"reason": "超出普通分页范围，可设置 OPENALEX_API_KEY 后重试"}
                break
            page += 1

        status = "COMPLETE"
        if failure:
            status = "PARTIAL" if rows else "FAILED"
        return list(rows.values()), {"status": status, "retrieved": len(rows), "reported_total": reported_total,
                                     "snapshots": snapshots, **failure}


def s2_openalex_id(index, sid, expected):
    from .representatives_w06 import doi_value, norm_title
    from .survey_sources import s2_headers

    base = f"https://api.semanticscholar.org/graph/v1/author/{sid}"
    headers = s2_headers()
    profile = snapshot(index.client, index.directory / "s2-author.json", base + "?fields=name", headers=headers)
    name = norm_title(profile["name"])
    offset, seen, matches = 0, set(), defaultdict(set)
    while offset is not None:
        query = urlencode({"fields": "externalIds,authors", "offset": offset, "limit": 50})
        page = snapshot(index.client, index.directory / f"s2-papers-{offset}.json",
                        f"{base}/papers?{query}", headers=headers)
        dois = {doi_value((paper.get("externalIds") or {}).get("DOI")) for paper in page["data"]
                if any(author.get("authorId") == sid for author in (paper.get("authors") or []))}
        dois = sorted(doi for doi in dois if doi and doi not in seen and not any(ch in doi for ch in ',|"'))
        seen.update(dois)
        if dois:
            for work in index.works(f"s2-dois-{offset}", "doi:" + "|".join(dois)):
                doi = doi_value(work.get("doi"))
                if doi not in dois:
                    continue
                for item in work["authorships"]:
                    author = item["author"]
                    aid = (author.get("id") or "").rsplit("/", 1)[-1]
                    if aid and (aid == expected or norm_title(author.get("display_name") or "") == name):
                        matches[aid].add(doi)
        if len(matches.get(expected, ())) >= 2 or len(seen) >= 50:
            break
        following = page.get("next")
        if following is not None and following <= offset:
            raise ValueError("Semantic Scholar 返回了无效的论文分页。")
        offset = following
    corroborated = sorted(aid for aid, works in matches.items() if len(works) >= 2)
    if expected in corroborated:
        resolved = expected
    elif len(corroborated) == 1 and not expected:
        resolved = corroborated[0]
    else:
        raise ValueError("无法用共同 DOI 将 Semantic Scholar 作者档案唯一对应到目标作者，请检查标识或改用 OpenAlex / ORCID。")
    return resolved, sorted(matches[resolved])


def resolve_teacher(index, teacher):
    author_id = teacher.get("openalex_id")
    if orcid := teacher.get("orcid"):
        profile = index.get("authors/orcid:" + orcid, "orcid-author")
        orcid_id = identifier(profile.get("id"), r"A[1-9]\d*", "ORCID 对应的 OpenAlex 作者 ID")
        if author_id and author_id != orcid_id:
            raise ValueError("配置中的 ORCID 和 OpenAlex ID 指向不同作者。")
        author_id = orcid_id
    matches = []
    if sid := teacher.get("semantic_scholar_id"):
        author_id, matches = s2_openalex_id(index, sid, author_id)
    profile = index.get(f"authors/{author_id}", "openalex-author")
    if identifier(profile.get("id"), r"A[1-9]\d*", "OpenAlex 作者 ID") != author_id:
        raise ValueError("OpenAlex 返回的作者与配置标识不一致。")
    return {**teacher, "openalex_id": author_id, "index_name": profile["display_name"], "shared_dois": matches}


def catalog(index, teacher, scope, focus, analysis):
    from .batch_sources import FIELDS, ranked_candidates

    start, end = (date(scope["representative_years"][0], 1, 1).isoformat(),
                  date(scope["representative_years"][1], 12, 31).isoformat())
    aid = teacher["openalex_id"]
    rows = index.works("teacher-works", f"author.id:{aid},from_publication_date:{start},to_publication_date:{end}",
                       fields=f"{FIELDS},abstract_inverted_index")
    matching = []
    for work in rows:
        authors = work["authorships"]
        own = [a for a in authors if ((a.get("author") or {}).get("id") or "").rsplit("/", 1)[-1] == aid]
        if start <= (work.get("publication_date") or "") <= end and own:
            work["teacher_role"] = max(3 if a.get("is_corresponding") else
                                       {"first": 2, "last": 1}.get(a.get("author_position"), 0) for a in own)
            matching.append(work)
    ranked, _ = ranked_candidates(matching, "0000-12-31", set())
    rank(ranked, focus, analysis, abstract_excerpt)
    return ranked


def representatives(index, teacher, scope, *, focus=None, analysis=None, discovery=None, probe=None,
                    openalex_only=True, warnings=None):
    works = catalog(index, teacher, scope, focus or {}, analysis)
    if not works:
        raise ValueError("该教师在配置年份内没有符合范围的 OpenAlex 作品。")
    picks, messages = recommend(works, scope, focus or {}, discovery or {}, probe=probe,
                                openalex_only=openalex_only, teacher_id=teacher["openalex_id"])
    if warnings is not None:
        warnings.extend(messages)
    return picks


def anchor_for(work):
    from .representatives_w06 import doi_value

    first = work["authorships"][0]
    name = (first.get("author") or {}).get("display_name") or first.get("raw_author_name") or ""
    surname = name.split(",", 1)[0].strip() if "," in name else (name.split() or [""])[-1]
    title = work["display_name"]
    prefix, separator, _ = title.partition(":")
    identifiers = work["identity_keys"]
    return {"title": title, "surname": surname, "aliases": [prefix] if separator else [],
            "alternative_titles": [], "arxiv": sorted(key[6:] for key in identifiers if key.startswith("arxiv:")),
            "dois": sorted({doi_value(key) for key in identifiers if key.startswith("10.")})}


def abstract_excerpt(work):
    if work.get("abstract_excerpt"):
        return work["abstract_excerpt"]
    abstract = work.get("abstract_inverted_index") or {}
    words = sorted((position, word) for word, positions in abstract.items() for position in positions)
    text = " ".join(word for _, word in words) or (work.get("abstract") or "").strip()
    sentences = re.split(r"(?<=[.?!])\s+(?=[A-Z])", text)
    selected = next((sentence for sentence in sentences if re.search(
        r"\bwe (?:propose|introduce|present|develop|design|release)\b", sentence, re.I)), sentences[0])
    if len(selected) > 420:
        return selected[:420].rsplit(" ", 1)[0]
    return selected


def survey_index(output, budget):
    from .fetch import FetchClient

    intervals = {"api.openalex.org": 1.15, "api.semanticscholar.org": 1.3}
    client = FetchClient(output / "http-cache", output / "fetch-ledger.jsonl", shared=True, timeout=20,
                         host_intervals=budget.intervals(intervals) if budget else intervals, budget=budget)
    return OpenAlex(client, output / "index")


def select_survey(config, output, *, budget=None, partial=False):
    from .batch_sources import FIELDS, ranked_candidates
    from .batch_w07 import write_jsonl
    from .investigation_intent import prepare
    from .smoke_w03 import write_json
    from .survey_sources import normalize_s2, s2_citing_pool, source_settings

    index = survey_index(output, budget)
    teacher = resolve_teacher(index, config["teacher"])
    scope = config["scope"]
    sources = source_settings(config.get("sources"))
    analysis = prepare(output, config.get("focus", {}), budget)
    include_abstract = bool(config.get("focus", {}).get("research_directions"))
    citation_fields = FIELDS + (",abstract_inverted_index" if include_abstract else "")
    focus = config.get("focus", {})
    pools, anchors, coverage = {}, [], {}
    s2_edges, unscoped = [], []
    requested = sources["citation_indexes"]
    indexed = {}

    def citations(work):
        key = work_id(work)
        if key not in indexed:
            indexed[key] = index.collect_works(key, citation_filter(work, scope),
                                               fields=citation_fields, partial=partial)
        return indexed[key]

    def probe(work):
        rows, provider = citations(work)
        if provider["status"] == "COMPLETE":
            return len(ranked_candidates(rows, "", set())[0])
        return None

    # A partial index retry must not silently replace an already chosen work.
    previous = output / "selection.json"
    pinned = None
    if previous.is_file() and not scope.get("representative_ids"):
        prior = json.loads(previous.read_bytes())
        pinned = [rep["key"] for rep in prior["representatives"]]
    auto_probe = requested == ["openalex"] and not scope.get("representative_ids") and not pinned
    warnings = []
    pick_scope = dict(scope, representative_ids=pinned, representative_count=len(pinned)) if pinned else scope
    works = representatives(index, teacher, pick_scope, focus=focus, analysis=analysis, warnings=warnings,
                            discovery=config.get("positive_discovery"), probe=probe if auto_probe else None,
                            openalex_only=requested == ["openalex"])
    if pinned:
        warnings = prior.get("selection_warnings", [])
    if not works:
        raise ValueError(" ".join(warnings))
    for warning in warnings:
        print(warning, flush=True)
    for work in works:
        key = work["id"].rsplit("/", 1)[-1]
        earliest = scope.get("citing_from", "0001-01-01")
        latest = scope["citing_to"]
        anchor = anchor_for(work)
        oa_rows, edges, providers = [], [], {}
        for provider in requested:
            if provider == "openalex":
                oa_rows, providers[provider] = citations(work)
            else:
                edges, providers[provider] = s2_citing_pool(
                    index.client, output / "s2-snapshots", key, anchor,
                    partial=False, include_abstract=include_abstract)
        bounded = [{**row, "index_sources": ["openalex"]} for row in oa_rows
                   if earliest <= (row.get("publication_date") or "") <= latest]
        if "semantic_scholar" in requested:
            s2_rows, scoped_edges, missing_dates = normalize_s2(edges, oa_rows, earliest, latest)
            providers["semantic_scholar"].update(eligible=len(s2_rows), missing_publication_date=missing_dates)
            bounded.extend(s2_rows)
            s2_edges.extend(scoped_edges)
            scoped_ids = {e["citing"]["paperId"] for e in scoped_edges}
            unscoped.extend(e for e in edges if e["citing"]["paperId"] not in scoped_ids)
        pools[key], _ = ranked_candidates(bounded, "", set())
        coverage[key] = {"providers": providers, "eligible_after_deduplication": len(pools[key])}
        anchors.append({**{k: work[k] for k in ("topic_score", "topic_hits", "named", "in_scope") if k in work},
                        "key": key, "publication_date": work["publication_date"], "openalex_id": work["id"],
                        "role": ("其他署名", "末位作者", "第一作者", "通讯作者")[work["teacher_role"]],
                        "indexed_citations": work["cited_by_count"], "anchor": anchor, "abstract_excerpt": abstract_excerpt(work),
                        "citation_snapshots": providers.get("openalex", {}).get("snapshots", [])})

    write_json(output / "source-coverage.json", coverage)
    if "semantic_scholar" in requested:
        write_jsonl(output / "s2-citing-pool.jsonl", s2_edges)
        write_jsonl(output / "s2-context-only.jsonl", unscoped)
    selection = {"teacher": teacher, "scope": scope, "representatives": anchors, "sources": sources,
                 "mode": "directed", "focus": config.get("focus", {}), "keyword_analysis": analysis}
    if not scope.get("representative_ids"):
        selection["representative_selection_policy"] = REPRESENTATIVE_SELECTION_POLICY
        selection["selection_warnings"] = warnings
    write_json(output / "selection.json", selection)
