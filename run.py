"""Run the citation pipeline or an individual project tool."""

import argparse
import json
import shutil
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path

from agent.call_budget import BudgetExceeded, CallBudget
from agent.survey import discovery_settings


ROOT = Path(__file__).resolve().parent
STAGES = ("sample", "fulltext", "locate", "judge", "review", "prominence", "report")
DISCOVERY_STAGES = (*STAGES[:5], "discovery", *STAGES[5:])
AUDIT_SEED = "w09-attribution-audit-v1"
REVIEW_FILES = ("manual-decisions.json", "source-followup.json", "relocations.json")
TOOLS = {
    "rewrite-report": "agent.report.survey",
    "fetch-demo": "agent.fetch.demo",
    "smoke-fetch": "agent.smoke_w03",
    "smoke-locate": "agent.locate_w04",
    "smoke-report": "agent.report.m2",
    "representatives": "agent.representatives_w06",
    "trial": "agent.batch_w07",
    "trial-recheck": "agent.batch_w07b",
    "classify-contexts": "agent.llm.context",
    "evaluate-contexts": "agent.llm.evaluate",
    "evaluate-anchored": "agent.llm.evaluate_anchored",
    "evaluation-review": "agent.llm.review_queue",
    "sample-batch": "agent.batch_w09",
    "publish-sample": "agent.report.w09_evidence",
    "screen-citations": "agent.batch_w10",
    "discover-positive": "agent.positive_discovery",
    "fetch-keyword-hits": "agent.existence_w10",
    "publish-existence": "agent.review_existence_w10",
    "verify-prominence": "agent.prominence_w10",
    "refresh-fellows": "agent.prominence_directories",
    "field-roster": "agent.field_roster",
    "check-roster": "agent.roster_check",
    "import-roster": "agent.roster_import",
    "publish-report": "agent.report.w11",
}


def copy_input(source, destination, relative_path):
    target = destination / relative_path
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source / relative_path, target)


def replay_judgments(runs, work):
    from agent.batch_w09 import model_inputs
    from agent.llm.evaluate import read_jsonl

    raw = "raw-decisions.jsonl"
    frozen = runs / "W-09"
    recorded = [{key: value for key, value in row.items() if key != "automatic"}
                for row in read_jsonl(frozen / raw)]
    reconstructed = [base for base, _, _ in model_inputs(runs, work)]
    if reconstructed != recorded:
        raise ValueError("定位、原文或模型输入与冻结判定不一致，无法复用历史判定。")
    copy_input(frozen, work, raw)


def replay_review(runs, output, work):
    from agent.llm.evaluate import read_json, read_jsonl, write_json
    from agent.llm.review_queue import tiered_queue
    from agent.report.w09_evidence import review_and_publish

    decisions = read_jsonl(work / "raw-decisions.jsonl")
    queue = tiered_queue(decisions, seed=AUDIT_SEED)
    write_json(work / "review-queue.json", queue)
    for name in REVIEW_FILES:
        copy_input(runs / "W-09", work, name)
    for item in read_json(work / "source-followup.json").values():
        if path := item.get("source_file"):
            copy_input(runs / "W-09", work, path)

    # Preserve the relative source paths used by reused W-07 evidence.
    prior = "W-07/manual-source-followup.json"
    if (runs / prior).is_file():
        copy_input(runs, output, prior)
        for item in read_json(runs / prior):
            if path := item.get("source_file"):
                copy_input(runs, output, Path("W-07") / path)
    review_and_publish(runs, work)


def report(runs, output, *, live):
    from agent.report.w11 import SOURCE_FILES, build

    for relative_path in SOURCE_FILES.values():
        source = Path(relative_path).relative_to("..")
        if source.parts[0] != "W-09":
            copy_input(runs, output, source)
    destination = output / "W-11"
    pdf, html = runs / "W-11/report.pdf", runs / "W-11/report.html"
    include_pdf = not live and pdf.is_file() and html.is_file()
    build(destination, frozen_sample=not live, include_pdf=include_pdf)
    if include_pdf:
        if (destination / "report.html").read_bytes() == html.read_bytes():
            copy_input(runs, output, "W-11/report.pdf")
        else:
            build(destination, frozen_sample=True, include_pdf=False)
    print(f"报告：{destination / 'report.html'}")


def verify_prominence(args, runs, output, work, configured, budget=None):
    from agent.prominence import build_survey
    from agent.prominence_w10 import DEFAULT_RULES, SURVEY_RULES, build

    destination = output / "prominence"
    rules = args.prominence_config or (SURVEY_RULES if configured else DEFAULT_RULES)
    if configured:
        from agent.auto_prominence import check_affiliations, verify

        coverage = build_survey(destination, work, rules,
                                verify_units=lambda rows: check_affiliations(destination, rows, budget),
                                auto_verify=lambda candidates, linked, settings: verify(
                                    destination, work, candidates, linked, settings, budget))
    else:
        coverage = build(runs, destination, rules, work=work if (work / "evidence-table.jsonl").is_file() else None)
    print(f"声望核验：{coverage['candidate_count']} 个候选，{coverage['review_records']} 条复核记录，"
          f"{coverage['positive_evidence']} 条同时核实作者头衔与正向引用的证据。{destination}")


@contextmanager
def reserve_output(output):
    output.mkdir(parents=True, exist_ok=True)
    lock_path = output / ".pipeline.lock"
    try:
        with lock_path.open("x", encoding="utf-8"):
            pass
    except FileExistsError as exc:
        raise ValueError(f"输出目录已锁定：{lock_path}。如果上次进程已异常结束，可以移除此锁文件后继续。") from exc
    try:
        yield lock_path
    finally:
        lock_path.unlink()


def pipeline(args):
    runs = args.runs.resolve()
    config = None
    if args.config:
        from agent.survey import read_config

        config = read_config(args.config)
        args.live = True
    default_output = ("runs-survey" if config else "runs-live" if args.live
                      else "runs-prominence" if args.stage == "prominence" else "runs-replay")
    output = (args.output or ROOT / default_output).resolve()
    if output.is_relative_to(runs) or runs.is_relative_to(output):
        raise ValueError("输出目录必须与冻结输入目录分开。")
    with reserve_output(output) as lock:
        run_stages(args, runs, output, lock, config)


def run_stages(args, runs, output, lock, config):
    from agent.auto_prominence import POLICY as HONOR_POLICY
    from agent.prominence import POSITIVE_PAPER_SCOPE
    from agent.field_roster import roster_digest
    from agent.prominence_w10 import SURVEY_RULES
    from agent.batch_w09 import classify, fetch_fulltexts, locate_citations, select_candidates
    from agent.llm.evaluate import read_json, write_json
    from agent.llm.survey_citation import POLICY as CITATION_POLICY
    from agent.parse.bibliography import LOCATE_POLICY
    from agent.positive_discovery import DISCOVERY_POLICY, discover
    from agent.report.w09_evidence import PUBLICATION_POLICY
    from agent.report.synthesis import REPORT_POLICY as WRITING_POLICY
    from agent.survey_sources import source_settings

    work = output / "W-09"
    state_path = output / "pipeline.json"
    mode = "survey" if config else ("live" if args.live else "replay")
    identity = {"runs": str(runs), "mode": mode}
    sources = source_settings(config.get("sources")) if config else None
    evidence_policies = {}
    discovery = config.get("positive_discovery") if config else None
    discovery_rules = args.prominence_config or SURVEY_RULES
    discovery_roster = roster_digest(discovery_rules) if discovery else None
    sequence = DISCOVERY_STAGES if discovery else STAGES
    if args.stage == "discovery" and not discovery:
        raise ValueError("定向检索需要在调查配置中设置 positive_discovery。")
    if config:
        identity["survey"] = {**{key: value for key, value in config.items() if key != "budget"}, "sources": sources}
    if state_path.is_file():
        state = read_json(state_path)
        if config and isinstance(previous_config := state.get("survey"), dict):
            previous_config["sources"] = source_settings(previous_config.get("sources"))
            if discovery and "positive_discovery" not in previous_config:
                previous_config["positive_discovery"] = discovery
            elif "positive_discovery" in previous_config:
                discovery_settings(previous_config["positive_discovery"])
        if {key: state.get(key) for key in identity} != identity:
            raise ValueError("输出目录已用于其他输入、调查配置或运行模式，请指定新的 --output。")
        completed = state["completed"]
        evidence_policies = state.get("evidence_policies", {})
        if discovery and (evidence_policies.get("discovery") != DISCOVERY_POLICY
                          or evidence_policies.get("discovery_roster") != discovery_roster):
            completed = [step for step in completed if step in STAGES[:5]]
        if config and args.stage == "all":
            budget_path = output / "call-budget.json"
            discovery_coverage = work / "discovery/coverage.json"
            if (discovery and budget_path.is_file() and discovery_coverage.is_file()
                    and read_json(budget_path)["limits"] != config.get("budget", {})
                    and any(row.get("stop_reason") == "BUDGET_LIMIT"
                            for row in read_json(discovery_coverage).values())):
                completed = [step for step in completed if step in STAGES[:5]]
            if evidence_policies.get("locate") != LOCATE_POLICY:
                completed = [step for step in completed if step in ("sample", "fulltext")]
            elif evidence_policies.get("judge") != CITATION_POLICY:
                completed = [step for step in completed if step in ("sample", "fulltext", "locate")]
            elif evidence_policies.get("review") != PUBLICATION_POLICY:
                completed = [step for step in completed if step in STAGES[:4]]
            elif (evidence_policies.get("prominence") != HONOR_POLICY or
                  evidence_policies.get("prominence_scope") != POSITIVE_PAPER_SCOPE or
                  evidence_policies.get("roster") != roster_digest(args.prominence_config or SURVEY_RULES)):
                completed = [step for step in completed if step not in ("prominence", "report")]
            elif evidence_policies.get("report") != WRITING_POLICY:
                completed = [step for step in completed if step != "report"]
    else:
        if any(item != lock for item in output.iterdir()):
            raise ValueError("请选择空目录或由此入口创建的输出目录。")
        completed = []
        write_json(state_path, {**identity, "completed": completed})

    budget = CallBudget(output / "call-budget.json", config.get("budget", {}), work=work) if config else None

    def checkpoint():
        pending = state_path.with_suffix(".tmp")
        write_json(pending, {**identity, "completed": completed,
                             **({"evidence_policies": evidence_policies} if config else {})})
        pending.replace(state_path)

    stages = sequence if args.stage == "all" else (args.stage,)
    for stage in stages:
        repeatable = sequence if config else ("prominence", "report")
        if stage in completed and not (stage in repeatable and args.stage == stage):
            print(f"[{stage}] 已完成")
            continue
        previous = sequence[:sequence.index(stage)]
        if stage == "prominence" and args.stage == stage and not config:
            previous = ()
        if any(step not in completed for step in previous):
            raise ValueError(f"{stage} 需要先完成 {', '.join(previous)}。")
        if config and stage == "discovery":
            # A retry may replace the shortlist before a budget pause or failure.
            completed = [step for step in completed if step in previous]
            checkpoint()
        print(f"[{stage}]", flush=True)
        if stage == "sample":
            if config:
                from agent.survey import select_survey

                select_survey(config, work, budget=budget, partial=args.stage == "all")
            else:
                select_candidates(runs, work)
        elif stage == "fulltext":
            if config:
                rows = fetch_fulltexts(runs, work, sources=sources, budget=budget, partial=args.stage == "all")
            else:
                rows = fetch_fulltexts(runs, work, frozen=None if args.live else runs / "W-09")
            write_json(work / "acquisition.json", rows)
        elif stage == "locate":
            locate_citations(runs, work, read_json(work / "acquisition.json"), partial=bool(config),
                             grobid=bool(sources and sources["openalex_grobid_fallback"]), budget=budget,
                             classify_scope=not args.live)
            if config:
                evidence_policies["locate"] = LOCATE_POLICY
        elif stage == "judge":
            if args.live:
                classify(runs, work, budget=budget, ranking=config.get("passage_reranking") if config else None)
                evidence_policies["judge"] = CITATION_POLICY
            else:
                replay_judgments(runs, work)
        elif stage == "review":
            if args.live:
                from agent.report.w09_evidence import review_and_publish

                size = read_json(work / "selection.json")["sample_size"]
                review_and_publish(runs, work, frozen_review=False, expected_papers=size, model_only=True)
            else:
                replay_review(runs, output, work)
            if config:
                from agent.representative_notes import build as build_representative_notes

                build_representative_notes(runs, work, sources, budget)
                evidence_policies["review"] = PUBLICATION_POLICY
        elif stage == "discovery":
            directory = work / "discovery"
            with reserve_output(directory):
                discover(argparse.Namespace(survey_run=output, output=directory, contexts=[], expect=[], **discovery),
                         budget=budget, rules_path=discovery_rules)
            evidence_policies["discovery"] = DISCOVERY_POLICY
            evidence_policies["discovery_roster"] = discovery_roster
        elif stage == "prominence":
            verify_prominence(args, runs, output, work, bool(config), budget)
            if config:
                evidence_policies["prominence"] = HONOR_POLICY
                evidence_policies["prominence_scope"] = POSITIVE_PAPER_SCOPE
                evidence_policies["roster"] = roster_digest(args.prominence_config or SURVEY_RULES)
        elif config:
            from agent.report.survey import build

            build(work, output / "W-11", budget=budget)
            evidence_policies["report"] = WRITING_POLICY
            print(f"报告：{output / 'W-11/report.html'}")
        else:
            report(runs, output, live=args.live)
        if config and stage in ("sample", "fulltext", "locate", "judge", "review", "discovery"):
            completed = [step for step in completed if step in previous or step == stage]
        elif stage in ("judge", "review"):
            completed = [step for step in completed if step not in ("prominence", "report")]
        elif stage == "prominence":
            completed = [step for step in completed if step not in (stage, "report")]
        if stage not in completed:
            completed.append(stage)
        checkpoint()

    if "report" in completed:
        print(f"证据表：{output / 'W-11/evidence-appendix.csv'}")


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["tools"]:
        parser = argparse.ArgumentParser(prog="run.py tools", description="运行历史阶段、诊断和评测工具。")
        parser.add_argument("name", choices=TOOLS)
        parser.add_argument("args", nargs=argparse.REMAINDER, help="直接传给该工具，例如 fetch-demo --help")
        tool = parser.parse_args(argv[1:])
        return subprocess.call([sys.executable, "-m", TOOLS[tool.name], *tool.args], cwd=ROOT)

    parser = argparse.ArgumentParser(description="依次抽样、取全文、定位、大模型分类、汇总证据、核验作者声望并生成报告。",
                                     epilog=("用 python -m pip install -r requirements.txt 安装依赖，在 .env 中设置 DEEPSEEK_API_KEY。"
                                             "运行 python run.py all --config survey-kaiyu-3papers.json 开始在线调查。"
                                             "用 run.py tools --help 查看独立工具。"))
    parser.add_argument("stage", nargs="?", choices=("all", *DISCOVERY_STAGES), default="all",
                        help="默认运行全部阶段。在线模式的 review 汇总证据，单独运行时须先完成前序阶段。")
    parser.add_argument("--runs", type=Path, default=ROOT / "runs", help="冻结输入目录，默认是项目 runs。")
    parser.add_argument("--config", type=Path, help="教师与调查范围的 JSON 配置，参见 survey-kaiyu-3papers.json。")
    parser.add_argument("--prominence-config", type=Path, help="声望核验规则与名录快照，新调查默认使用 data/prominence/survey-rules.json。")
    parser.add_argument("--output", type=Path, help="输出目录，配置调查默认写入 runs-survey。")
    parser.add_argument("--live", action="store_true", help="对旧的固定样本执行在线模式。配置调查默认联网。")
    try:
        pipeline(parser.parse_args(argv))
    except (OSError, ValueError, RuntimeError, BudgetExceeded) as exc:
        parser.exit(1, f"运行暂停：{exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
