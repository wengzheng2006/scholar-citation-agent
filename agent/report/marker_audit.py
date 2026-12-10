"""Reconcile every located marker to a reviewed M2 evidence record."""

from copy import deepcopy


def location(paragraph, start, end, snapshot):
    return {"snapshot": snapshot, "paragraph_number": paragraph, "char_start": start, "char_end": end}


def locate_unique(paragraphs, fragment, snapshot):
    locations = [location(number, text.index(fragment), text.index(fragment) + len(fragment), snapshot)
                 for number, text in paragraphs.items() if fragment in text and text.count(fragment) == 1]
    if len(locations) != 1:
        raise ValueError(f"Cannot uniquely locate {fragment!r}")
    return locations[0]


def reconcile(review, scans, docs, existing):
    paragraphs = {d["sample_id"]: {p["paragraph_number"]: p["text"] for p in d["paragraphs"]} for d in docs}
    raw_hits = {(scan["sample_id"], hit["paragraph_number"], hit["char_start"]): hit
                for scan in scans for hit in scan["hits"]}
    reviewed = {}
    for sample, number, start, eid, action, target, purpose, reason in review["hits"]:
        key = sample, number, start
        if key in reviewed or key not in raw_hits:
            raise ValueError(f"Unknown or repeated raw marker {key}")
        hit = raw_hits[key]
        text = paragraphs[sample][number]
        if text[start:hit["char_end"]] != hit["marker"]:
            raise ValueError(f"Marker text changed for {key}")
        reviewed[key] = {"sample_id": sample, "marker": hit["marker"], "paragraph_number": number,
                         "marker_char_start": start, "marker_char_end": hit["char_end"],
                         "evidence_id": eid, "decision": action, "semantic_object": target, "use": purpose,
                         "reason": reason, "excerpt": text[max(0, start - 86):hit["char_end"] + 94]}
    if set(reviewed) != set(raw_hits):
        raise ValueError("The marker audit omitted a raw hit")

    rows = {row["evidence_id"]: row for row in existing}
    for extra in review["additional_records"]:
        eid = extra["evidence_id"]
        row = deepcopy(rows[extra["base_evidence_id"]])
        sample = row["sample_id"]
        snapshot = row["location"]["snapshot"]
        hit, = [h for h in reviewed.values() if h["evidence_id"] == eid and h["decision"] == "ADDED"]
        quote = extra["quote"]
        loc = locate_unique(paragraphs[sample], quote, snapshot)
        if hit["paragraph_number"] != loc["paragraph_number"] or not (
            loc["char_start"] <= hit["marker_char_start"] < hit["marker_char_end"] <= loc["char_end"]
        ):
            raise ValueError(f"The added quote does not include its marker for {eid}")
        loc.update(marker_char_start=hit["marker_char_start"], marker_char_end=hit["marker_char_end"])
        row.update(evidence_id=eid, label=extra["label"], quote=quote, location=loc, reason=extra["reason"],
                   nature=extra["nature"], nature_source="M2 v0.8 marker reconciliation",
                   resource_type=extra.get("resource_type"),
                   positive_evidence=bool({"ADOPT", "EXTEND", "PRAISE"}.intersection(extra["nature"])))
        row["support"] = [{**part, "location": locate_unique(paragraphs[sample], part["quote"], snapshot)}
                          for part in extra["support"]]
        if "anchor_method_source" in extra:
            row["anchor_method_source"] = extra["anchor_method_source"]
        rows[eid] = row

    for eid, row in rows.items():
        sources = [hit for hit in reviewed.values() if hit["evidence_id"] == eid]
        primary, = [hit for hit in sources if hit["decision"] in {"RETAINED", "ADDED"}]
        loc = row["location"]
        if (primary["sample_id"], primary["paragraph_number"], primary["marker_char_start"]) != (
            row["sample_id"], loc["paragraph_number"], loc["marker_char_start"]
        ):
            raise ValueError(f"Primary span does not match evidence for {eid}")
        if len({(h["semantic_object"], h["use"]) for h in sources}) != 1:
            raise ValueError(f"Merged hits have different purposes for {eid}")
        row["semantic_object"] = primary["semantic_object"]
        row["use"] = primary["use"]
        row["marker_occurrences"] = len(sources)
    if {h["evidence_id"] for h in reviewed.values()} != set(rows):
        raise ValueError("Audited evidence IDs do not match the evidence table")
    return list(rows.values()), list(reviewed.values())
