"""Run the citation pipeline or an individual project tool."""

import argparse
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path

from agent.call_budget import BudgetExceeded, CallBudget


ROOT = Path(__file__).resolve().parent
STAGES = ("select", "discovery", "prominence", "report")
TOOLS = {
    "check-llm": "agent.llm.check",
    "rewrite-report": "agent.report.survey",
    "fetch-demo": "agent.fetch.demo",
    "smoke-fetch": "agent.smoke_w03",
    "smoke-locate": "agent.locate_w04",
    "smoke-report": "agent.report.m2",
    "representatives": "agent.representatives_w06",
    "trial": "agent.batch_w07",
    "classify-contexts": "agent.llm.context",
    "evaluate-contexts": "agent.llm.evaluate",
    "evaluate-anchored": "agent.llm.evaluate_anchored",
    "evaluation-review": "agent.llm.review_queue",
    "screen-citations": "agent.batch_w10",
    "discover-positive": "agent.positive_discovery",
    "fetch-keyword-hits": "agent.existence_w10",
    "publish-existence": "agent.review_existence_w10",
    "verify-prominence": "agent.prominence_w10",
    "refresh-fellows": "agent.prominence_directories",
    "field-roster": "agent.field_roster",
    "check-roster": "agent.roster_check",
    "import-manual-honors": "agent.import_manual_honors",
    "import-roster": "agent.roster_import",
}


def verify_prominence(args, output, work, budget):
    from agent.prominence import build_survey
    from agent.prominence_w10 import SURVEY_RULES

    destination = output / "prominence"
    from agent.auto_prominence import check_affiliations, verify
    coverage = build_survey(destination, work, args.prominence_config or SURVEY_RULES,
                            verify_units=lambda rows: check_affiliations(destination, rows, budget),
                            auto_verify=lambda candidates, linked, settings: verify(
                                destination, work, candidates, linked, settings, budget))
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
    from agent.survey import read_config, select_survey
    from agent.llm.evaluate import read_json, write_json
    from agent.context_retry import archive_context_attempt, pending_context_works, retry_message
    from agent.positive_discovery import DISCOVERY_POLICY, discover
    import hashlib
    from agent.field_roster import IDENTITIES, roster_digest
    from agent.prominence_w10 import SURVEY_RULES
    from agent.auto_prominence import POLICY as HONOR_POLICY
    from agent.prominence import POSITIVE_PAPER_SCOPE
    from agent.llm.survey_citation import POLICY as CITATION_POLICY
    from agent.parse.bibliography import LOCATE_POLICY
    from agent.report.synthesis import REPORT_POLICY
    from agent.representative_notes import build as notes
    from agent.report.survey import build

    if not args.config.is_file():
        raise ValueError("未找到本地配置。请先运行 python run.py wizard 或用 --config 指定已有文件。")
    config = read_config(args.config)
    output = args.output.resolve()
    runs = ROOT / "runs"
    if output.is_relative_to(runs) or runs.is_relative_to(output):
        raise ValueError("输出目录必须与冻结输入目录分开。")
    work = output / "W-09"
    state_path = output / "pipeline.json"

    def show_options():
        if output.parent.parent == ROOT / "investigations" and output.name == "output":
            print(f"继续调查  python run.py resume {output.parent.name}")
            print(f"离线阶段报告  python run.py partial-report {output.parent.name}")
        else:
            print(f'继续调查  python run.py all --config "{args.config}" --output "{output}"')
            print(f'离线阶段报告  python run.py partial-report --output "{output}"')

    rules = args.prominence_config or SURVEY_RULES
    policies = {"discovery": [DISCOVERY_POLICY, roster_digest(rules), LOCATE_POLICY, CITATION_POLICY],
                "prominence": [HONOR_POLICY, POSITIVE_PAPER_SCOPE, hashlib.sha256(IDENTITIES.read_bytes()).hexdigest()],
                "report": REPORT_POLICY}
    identity = {"mode": "directed", "survey": {k: v for k, v in config.items() if k != "budget"}}
    with reserve_output(output) as lock:
        if state_path.exists():
            state = read_json(state_path)
            if any(state.get(k) != v for k, v in identity.items()):
                raise ValueError("旧版调查或配置不同，请更换输出目录。")
        else:
            if any(item != lock for item in output.iterdir()):
                raise ValueError("请选择空的输出目录。")
            state = {**identity, "completed": [], "evidence_policies": {}}
        done = state["completed"]
        def save(status, stage=None, message=None):
            state.update(status=status, current=stage, message=message)
            tmp = state_path.with_suffix(".tmp")
            write_json(tmp, state)
            tmp.replace(state_path)
        retry_context = args.stage == "all" and "discovery" in done and pending_context_works(work)
        for stage, policy in policies.items():
            if stage in done and state["evidence_policies"].get(stage) != policy:
                if stage == "discovery":
                    # Completed v10 discovery remains valid for downstream-only resumes.
                    if (not retry_context and args.stage in ("all", "prominence", "report")
                            and state["evidence_policies"].get(stage) == ["directed-review-v10-topic", *policy[1:]]):
                        continue
                    # These retries rebuild discovery from the original, frozen selection.
                    if retry_context and any(state["evidence_policies"].get(stage) == [old, *policy[1:]]
                                             for old in ("directed-review-v8", "directed-review-v9-priority",
                                                         "directed-review-v10-topic")):
                        continue
                    raise ValueError("检索策略或名册已变更，请使用新目录，避免复用过期批次。")
                del done[done.index(stage):]
        limits = config.get("budget", {})
        budget_path = output / "call-budget.json"
        stats = work / "discovery/coverage.json"
        if ("discovery" in done and stats.exists() and budget_path.exists()
                and read_json(budget_path)["limits"] != limits
                and any(r["stop_reason"] == "BUDGET_LIMIT" for r in read_json(stats).values())):
            del done[1:]
        if retry_context:
            archive_context_attempt(output)
            prior = read_json(stats)
            if any(prior[key].get("retry_index") for key in retry_context):
                done.clear()
            else:
                del done[1:]
        if output.name == "output" and output.parent.parent == ROOT / "investigations":
            (output.parent / "pause").unlink(missing_ok=True)
        if args.stage == "all" and done == list(STAGES):
            save("completed")
            print(f"报告：{output / 'W-11/report.html'}")
            return
        save("ready")
        budget = CallBudget(budget_path, limits, work=work)
        for stage in STAGES if args.stage == "all" else [args.stage]:
            if stage in done and args.stage == "all":
                continue
            index = STAGES.index(stage)
            if done[:index] != list(STAGES[:index]):
                raise ValueError(f"请先完成 {STAGES[index-1]}。")
            del done[index:]
            save("running", stage)
            print(f"[{index+1}/4] {stage}", flush=True)
            try:
                if stage != "select" or args.stage == "all":
                    from agent.llm_config import get_api_key, model_config
                    llm = model_config()
                    llm.validate_budget(limits)
                    if llm.key is not None:
                        get_api_key(llm)
                if stage == "select":
                    select_survey(config, work, budget=budget)
                elif stage == "discovery":
                    directory = work / "discovery"
                    with reserve_output(directory):
                        discover(argparse.Namespace(survey_run=output, output=directory, contexts=[], expect=[],
                                                    **config["positive_discovery"]), budget=budget, rules_path=rules)
                    if any(r["stop_reason"] == "BUDGET_LIMIT" for r in read_json(stats).values()):
                        raise BudgetExceeded("定向检索已保存断点，请调整预算后续跑。")
                elif stage == "prominence":
                    verify_prominence(args, output, work, budget)
                else:
                    if not (work / "representative-notes.jsonl").exists() or state.get("retry_notes"):
                        state["retry_notes"] = True
                        notes(runs, work, read_json(work / "selection.json")["sources"], budget)
                        budget.check_pause()
                        if budget.blocked:
                            raise BudgetExceeded("代表作补充核查达到预算。")
                        state.pop("retry_notes", None)
                    build(work, output / "W-11", budget=budget)
                budget.check_pause()
                if budget.blocked:
                    raise BudgetExceeded(f"已达到 {budget.blocked['limit']}，请调整后续跑。")
            except (Exception, KeyboardInterrupt) as exc:
                save("paused" if isinstance(exc, (BudgetExceeded, KeyboardInterrupt)) else "failed", stage, str(exc))
                show_options()
                raise
            done.append(stage)
            # A downstream resume must not relabel old discovery batches as newly verified.
            state["evidence_policies"].update({name: policy for name, policy in policies.items()
                                               if name == stage or name not in done})
            pending = pending_context_works(work) if stage == "discovery" else []
            if pending:
                save("paused", "discovery", retry_message(pending))
                print(state["message"])
                show_options()
                return
            else:
                save("completed" if stage == "report" else "ready")
        if "report" in done:
            print(f"报告：{output / 'W-11/report.html'}")


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        argv = ["--help"]
    if argv[0] == "partial-report":
        from agent.tasks import find_task
        from agent.report.partial import generate
        parser = argparse.ArgumentParser(description="根据已保存的调查资料生成离线阶段报告，保留原断点。")
        group = parser.add_mutually_exclusive_group(required=True)
        group.add_argument("task", nargs="?", help="网页或向导任务编号")
        group.add_argument("--output", type=Path, help="独立调查输出目录")
        args = parser.parse_args(argv[1:])
        try:
            root = args.output or find_task(args.task) / "output"
            print(generate(root))
        except (ValueError, OSError, RuntimeError) as exc:
            parser.error(str(exc))
        return 0
    if argv[0] == "web":
        if not (ROOT / "frontend/dist/index.html").is_file():
            raise SystemExit("请先在 frontend 目录运行 pnpm install 和 pnpm run build")
        import uvicorn
        uvicorn.run("agent.web:app", host="127.0.0.1", port=8000)
        return 0
    if argv[0] in ("wizard", "tasks", "status", "resume"):
        from agent.tasks import command
        try:
            argv = command(argv)
        except (ValueError, OSError, EOFError) as exc:
            print(exc, file=sys.stderr)
            return 1
        if not argv:
            return 0
    if argv[:1] == ["tools"]:
        parser = argparse.ArgumentParser(prog="run.py tools", description="运行历史阶段、诊断和评测工具。")
        parser.add_argument("name", choices=TOOLS)
        parser.add_argument("args", nargs=argparse.REMAINDER, help="直接传给该工具，例如 fetch-demo --help")
        tool = parser.parse_args(argv[1:])
        python_args = ["-X", "utf8"] if sys.flags.utf8_mode else []
        return subprocess.call([sys.executable, *python_args, "-m", TOOLS[tool.name], *tool.args], cwd=ROOT)

    parser = argparse.ArgumentParser(description="选篇与索引、定向检索、声望核验、生成报告", epilog="交互命令 wizard | tasks | status ID | resume ID | partial-report ID | web | tools --help")
    parser.add_argument("stage", nargs="?", choices=("all", *STAGES), default="all")
    parser.add_argument("--config", type=Path, default=ROOT / "survey-kaiyu-3papers.json")
    parser.add_argument("--prominence-config", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "runs-directed")
    try:
        pipeline(parser.parse_args(argv))
    except (OSError, ValueError, RuntimeError, BudgetExceeded) as exc:
        parser.exit(1, f"运行暂停：{exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
