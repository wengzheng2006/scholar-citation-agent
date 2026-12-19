"""Ordering preferences apply only to the review queue, never to evidence standards."""

LABELS = {"prestige": "作者声望", "keywords": "关键词相关性", "citation_types": "引用类型"}
DEFAULT_PRIORITY = list(LABELS)


def effective_priority(focus):
    order = focus.get("priority", DEFAULT_PRIORITY)
    if (not isinstance(order, list) or len(order) != len(LABELS)
            or not all(isinstance(k, str) for k in order) or set(order) != set(LABELS)):
        raise ValueError("核查优先级须按任意顺序各填写一次 prestige、keywords、citation_types")
    enabled = {"prestige": True, "keywords": focus.get("research_directions"),
               "citation_types": focus.get("citation_types")}
    return [k for k in order if enabled[k]]


def sort_reviews(rows, records, focus, levels):
    order = effective_priority(focus)
    terms = {term.strip().casefold() for term in focus.get("research_directions", [])}
    preferred = focus.get("citation_types", [])

    def priority(row):
        work = row["work"]
        pid = work["id"].rstrip("/").rsplit("/", 1)[-1]
        evidence = records[row["anchor_key"], pid].get("evidence") or {}
        text = (work["display_name"] + " " + row["fragment_quote"]).casefold()
        scores = {"prestige": levels[row["screening_level"]],
                  "keywords": sum(term in text for term in terms),
                  "citation_types": int(evidence.get("label") in preferred)}
        row["priority_scores"] = {k: scores[k] for k in order}
        return (*(-scores[k] for k in order), bool(row.get("context_recovery")), row["discovery_rank"])

    rows.sort(key=priority)
    for position, row in enumerate(rows, 1):
        row["discovery_rank"] = position
