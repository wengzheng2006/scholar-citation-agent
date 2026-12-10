"""Freeze citation pools and sample by elapsed years since anchor publication."""

from collections import Counter, defaultdict
from datetime import date
from urllib.parse import urlencode

from .batch_sources import ANCHOR_DATES, FIELDS, ranked_candidates, read_json
from .fetch import FetchClient, FetchError
from .smoke_w03 import write_json


BINS = ("0-1", "2-3", "4+")
WEIGHTS = (40, 35, 25)


def bucket(anchor_date, citing_date):
    years = citing_date.year - anchor_date.year - ((citing_date.month, citing_date.day) < (anchor_date.month, anchor_date.day))
    if citing_date <= anchor_date:
        raise ValueError("A citing publication must be later than its anchor")
    return BINS[0] if years <= 1 else BINS[1] if years <= 3 else BINS[2]


def quotas(count):
    amounts = [count * weight // 100 for weight in WEIGHTS]
    order = sorted(range(len(BINS)), key=lambda i: (-(count * WEIGHTS[i] % 100), i))
    for i in order[:count - sum(amounts)]:
        amounts[i] += 1
    return dict(zip(BINS, amounts))


def stratified_select(pools, cutoffs, count):
    goal = quotas(count)
    used = set()
    selected = []
    stats = {}
    for key, pool in pools.items():
        by_bin = defaultdict(list)
        for rank, work in enumerate(pool, 1):
            name = bucket(date.fromisoformat(cutoffs[key]), date.fromisoformat(work["publication_date"]))
            by_bin[name].append((rank, work))
        actual = Counter()
        cross_pool_duplicates = Counter()
        chosen = []
        positions = dict.fromkeys(BINS, 0)

        def take(name, *, backfill):
            entries = by_bin[name]
            while positions[name] < len(entries):
                rank, work = entries[positions[name]]
                positions[name] += 1
                if used.intersection(work["identity_keys"]):
                    cross_pool_duplicates[name] += 1
                    continue
                used.update(work["identity_keys"])
                actual[name] += 1
                chosen.append({"anchor_key": key, "rank_in_pool": rank, "age_bin": name,
                               "quota_backfill": backfill, "format_slot": None, "work": work})
                return True
            return False

        for name in BINS:
            for _ in range(goal[name]):
                if not take(name, backfill=False):
                    break
        first_pass = actual.copy()
        while len(chosen) < count:
            order = sorted(zip(BINS, WEIGHTS), key=lambda pair: -pair[1] / (actual[pair[0]] + 1))
            if not any(take(name, backfill=True) for name, _ in order):
                break
        selected.extend(chosen)
        stats[key] = {"eligible_by_bin": {name: len(by_bin[name]) for name in BINS}, "quota": goal,
                      "original_quota_filled": dict(first_pass), "selected_by_bin": {name: actual[name] for name in BINS},
                      "quota_deficit": {name: goal[name] - first_pass[name] for name in BINS if first_pass[name] < goal[name]},
                      "cross_pool_duplicates_skipped": dict(cross_pool_duplicates), "unfilled_slots": count - len(chosen)}
    return selected, stats


def sample(anchors, output, original, *, count, as_of):
    index = output / "index"
    index.mkdir(parents=True, exist_ok=True)
    client = FetchClient(output / "http-cache", output / "fetch-ledger.jsonl", timeout=16, max_attempts=3,
                         backoff=2, max_retry_wait=8, host_intervals={"api.openalex.org": 1.15})
    baseline = read_json(original / "selection.json")
    prominence = {tuple(pair) for pair in baseline["prominence_seed_pairs"]}
    pools, cutoffs, metadata = {}, {}, {}
    for anchor in anchors:
        key = anchor["key"]
        cutoff = ANCHOR_DATES.get(key, f'{anchor["year"]}-12-31')
        cutoffs[key] = cutoff
        rows = []
        queries = []
        page = 1
        fallback = None
        while True:
            query = urlencode({"filter": f'cites:{anchor["openalex_id"].rsplit("/", 1)[-1]},from_publication_date:{anchor["year"]}-01-01,to_publication_date:{as_of}',
                               "per_page": 100, "page": page, "sort": "publication_date:desc", "select": FIELDS})
            url = "https://api.openalex.org/works?" + query
            path = index / f"{key}-openalex-page-{page}.json"
            if not path.exists():
                known_snapshot = original / "index" / f"{key}-openalex-{page}.json"
                old_url = baseline["pools"][key]["query_url"]
                if page == 1 and known_snapshot.is_file() and old_url == url:
                    path.write_bytes(known_snapshot.read_bytes())
                else:
                    try:
                        path.write_bytes(client.get(url).body)
                    except FetchError as exc:
                        if not rows:
                            raise
                        fallback = {"failed_page": page, "http_status": exc.status, "reason": exc.reason, "url": url}
                        break
            raw = read_json(path)
            rows.extend(raw["results"])
            queries.append({"snapshot": path.name, "url": url, "rows": len(raw["results"])})
            if len(rows) >= raw["meta"]["count"] or len(raw["results"]) < 100:
                break
            page += 1
        unique = {work["id"]: work for work in rows}
        pools[key], summary = ranked_candidates(list(unique.values()), cutoff, prominence)
        metadata[key] = {**summary, "cutoff": cutoff, "indexed_hits": raw["meta"]["count"], "raw_rows": len(rows),
                         "unique_ids": len(unique), "queries": queries, "partial_pool_reason": fallback}
        print(key, len(rows), len(pools[key]), flush=True)
    selected, stats = stratified_select(pools, cutoffs, count)
    years = lambda records: dict(sorted(Counter(w["work"]["publication_date"][:4] for w in records).items()))
    write_json(output / "stratified-selection.json", {"as_of": as_of, "per_anchor_requested": count,
        "weights_pct": dict(zip(BINS, WEIGHTS)), "remainder": "largest remainder; fill shortages by weight/(filled+1)",
        "publication_age_basis": "Completed years between the canonical anchor and citing paper publication dates",
        "before_by_publication_year": years(baseline["selected"]), "after_by_publication_year": years(selected),
        "overlap_with_original": len({x["work"]["id"] for x in selected} & {x["work"]["id"] for x in baseline["selected"]}),
        "prominence_seed_pairs": baseline["prominence_seed_pairs"], "selection_by_anchor": stats,
        "index_metadata": metadata, "selected": selected})
    return selected
