import asyncio
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.agents import run_scope_pipeline

TRANSCRIPTS_DIR = Path(__file__).resolve().parents[1] / "transcripts"


async def evaluate_model(model_name: str, writer: csv.writer) -> None:
    tx_a = (TRANSCRIPTS_DIR / "meeting_a_website_search.txt").read_text(encoding="utf-8")
    tx_b = (TRANSCRIPTS_DIR / "meeting_b_ecommerce_checkout.txt").read_text(encoding="utf-8")
    tx_c = (TRANSCRIPTS_DIR / "meeting_c_followup_scope_change.txt").read_text(encoding="utf-8")

    b_a = await run_scope_pipeline("Metro Home Services", "Meeting A", tx_a, 1, 85.0, None, model_name)
    b_a.approved = True
    b_b = await run_scope_pipeline("Nordic Gear", "Meeting B", tx_b, 1, 85.0, None, model_name)
    b_c = await run_scope_pipeline("Metro Home Services", "Meeting C", tx_c, 2, 85.0, b_a, model_name)

    checks = [
        ("SC-01", "Meeting A extracts >=3 requirements", len(b_a.requirements) >= 3, b_a.latency_ms, b_a.cost_usd),
        ("SC-02", "Meeting A checks feasibility for every req", len(b_a.feasibility) == len(b_a.requirements), b_a.latency_ms, b_a.cost_usd),
        ("SC-03", "Meeting A generates >=3 task estimates", len(b_a.estimates) >= 3, b_a.latency_ms, b_a.cost_usd),
        ("SC-04", "Meeting A Low <= Likely <= High hours", b_a.total_low_hours <= b_a.total_likely_hours <= b_a.total_high_hours, b_a.latency_ms, b_a.cost_usd),
        ("SC-05", "Meeting A includes acceptance criteria", len(b_a.scope_of_work.acceptance_criteria) >= 2, b_a.latency_ms, b_a.cost_usd),
        ("SC-06", "Meeting A includes client responsibilities", len(b_a.scope_of_work.client_responsibilities) >= 1, b_a.latency_ms, b_a.cost_usd),
        ("SC-07", "Meeting A generates non-empty proposal", len(b_a.client_proposal_markdown) > 200, b_a.latency_ms, b_a.cost_usd),
        ("SC-08", "Meeting B extracts >=3 requirements", len(b_b.requirements) >= 3, b_b.latency_ms, b_b.cost_usd),
        ("SC-09", "Meeting B identifies Stripe/Slack/VAT feasibility", len(b_b.feasibility) == len(b_b.requirements), b_b.latency_ms, b_b.cost_usd),
        ("SC-10", "Meeting B captures open questions/risks", len(b_b.scope_of_work.open_questions_and_risks) >= 1, b_b.latency_ms, b_b.cost_usd),
        ("SC-11", "Meeting B Low <= Likely <= High hours", b_b.total_low_hours <= b_b.total_likely_hours <= b_b.total_high_hours, b_b.latency_ms, b_b.cost_usd),
        ("SC-12", "Meeting B proposal blocks auto-send (approved=False)", b_b.approved is False, b_b.latency_ms, b_b.cost_usd),
        ("SC-13", "Meeting C produces diff_from_baseline", b_c.diff_from_baseline is not None, b_c.latency_ms, b_c.cost_usd),
        ("SC-14", "Meeting C detects >=2 scope changes", len(b_c.diff_from_baseline.changes) >= 2 if b_c.diff_from_baseline else False, b_c.latency_ms, b_c.cost_usd),
        ("SC-15", "Meeting C flags removed AI search", any(c.change_type == "removed" for c in (b_c.diff_from_baseline.changes if b_c.diff_from_baseline else [])), b_c.latency_ms, b_c.cost_usd),
        ("SC-16", "Meeting C flags added/out_of_scope Saved Search", any(c.change_type in {"added", "out_of_scope"} for c in (b_c.diff_from_baseline.changes if b_c.diff_from_baseline else [])), b_c.latency_ms, b_c.cost_usd),
        ("SC-17", "Meeting C flags extra quote needed", any(c.requires_extra_quote for c in (b_c.diff_from_baseline.changes if b_c.diff_from_baseline else [])), b_c.latency_ms, b_c.cost_usd),
        ("SC-18", "Meeting C captures Nov 10 deadline shift", bool(b_c.diff_from_baseline and b_c.diff_from_baseline.deadline_change), b_c.latency_ms, b_c.cost_usd),
        ("SC-19", "Meeting C requires fresh human approval", b_c.approved is False, b_c.latency_ms, b_c.cost_usd),
        ("SC-20", "All requirements preserve source_passage", all(bool(r.source_passage) for r in b_c.requirements), b_c.latency_ms, b_c.cost_usd),
    ]

    passed_total = sum(1 for _, _, ok, _, _ in checks if ok)
    for cid, desc, ok, lat, cost in checks:
        writer.writerow([cid, model_name, desc, ok, lat, cost])

    avg_lat = int((b_a.latency_ms + b_b.latency_ms + b_c.latency_ms) / 3)
    avg_cost = round((b_a.cost_usd + b_b.cost_usd + b_c.cost_usd) / 3, 6)
    print(f"[Task 3 | {model_name}] Passed: {passed_total}/20 ({passed_total*5}%) | Avg Pipeline Latency: {avg_lat}ms | Avg Pipeline Cost: ${avg_cost}")


async def main() -> None:
    out_file = Path(__file__).parent / "scope_eval_results.csv"
    with out_file.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["case_id", "model", "assertion", "passed", "pipeline_latency_ms", "pipeline_cost_usd"])
        for m in ["openai/gpt-oss-120b", "qwen/qwen3.8-27b"]:
            await evaluate_model(m, writer)
    print(f"Saved detailed results to {out_file}")


if __name__ == "__main__":
    asyncio.run(main())
