import asyncio
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
import anthropic
import httpx
from dotenv import load_dotenv
from app.knowledge_client import check_product_capability
from app.schemas import (
    FeasibilityResult,
    ProjectVersionBundle,
    RequirementItem,
    ScopeDiffReport,
    ScopeOfWork,
    TaskEstimate,
)

ROOT_ENV = Path(__file__).resolve().parents[2] / ".env"
load_dotenv(ROOT_ENV, override=True)


def _extract_json(raw: str):
    txt = raw.strip()
    if txt.startswith("```"):
        lines = txt.splitlines()
        if lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].startswith("```"):
            lines = lines[:-1]
        txt = "\n".join(lines).strip()
    return json.loads(txt)


def _calc_cost(model: str, in_tok: int, out_tok: int) -> float:
    if not model.startswith("claude-"):
        return 0.0
    in_r, out_r = (0.80, 4.00) if "haiku" in model else (3.00, 15.00)
    return round((in_tok * in_r + out_tok * out_r) / 1_000_000, 6)


async def _call_agent(model_name: str, system_prompt: str, user_prompt: str, json_mode: bool = True) -> tuple[str, int, int]:
    load_dotenv(ROOT_ENV, override=True)
    provider = os.getenv("LLM_PROVIDER", "openai_compat").strip()
    if provider == "anthropic" and model_name.startswith("claude-"):
        client = anthropic.AsyncAnthropic(api_key=os.getenv("ANTHROPIC_API_KEY", "").strip())
        msg = await client.messages.create(
            model=model_name,
            max_tokens=1600,
            temperature=0.1,
            system=system_prompt,
            messages=[{"role": "user", "content": user_prompt}],
        )
        return msg.content[0].text.strip(), msg.usage.input_tokens, msg.usage.output_tokens

    base_url = os.getenv("OPENAI_COMPAT_BASE_URL", "https://api.groq.com/openai/v1").strip().rstrip("/")
    api_key = os.getenv("OPENAI_COMPAT_API_KEY", "").strip()
    headers = {"Authorization": f"Bearer {api_key}"}
    payload: dict = {
        "model": model_name.strip(),
        "temperature": 0.1,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    if json_mode:
        payload["response_format"] = {"type": "json_object"}
    if "gpt-oss" in model_name:
        payload["reasoning_effort"] = "low"

    async with httpx.AsyncClient(timeout=120.0) as client:
        for attempt in range(6):
            try:
                try:
                    resp = await client.post(f"{base_url}/chat/completions", headers=headers, json=payload)
                except httpx.TransportError:
                    if attempt < 5:
                        await asyncio.sleep(5.0)
                        continue
                    raise
            except httpx.ConnectError:
                if attempt < 5:
                    await asyncio.sleep(5.0)
                    continue
                raise
            if resp.status_code == 429 and attempt < 5:
                wait_s = float(resp.headers.get("retry-after", 10)) + 1.0
                await asyncio.sleep(min(wait_s, 30.0))
                continue
            if resp.status_code != 200:
                raise RuntimeError(f"LLM HTTP {resp.status_code} for model={model_name}: {resp.text}")
            data = resp.json()
            text = data["choices"][0]["message"]["content"].strip()
            usage = data.get("usage", {})
            return text, int(usage.get("prompt_tokens", 0)), int(usage.get("completion_tokens", 0))
    raise RuntimeError("Rate limit retries exhausted")


def chunk_transcript(transcript: str, max_chars: int = 3500, overlap: int = 350) -> list[str]:
    cleaned = transcript.strip()
    if len(cleaned) <= max_chars:
        return [cleaned] if cleaned else []

    chunks: list[str] = []
    start = 0
    while start < len(cleaned):
        end = min(len(cleaned), start + max_chars)
        if end < len(cleaned):
            nl = cleaned.rfind("\n", start + max_chars // 2, end)
            if nl != -1:
                end = nl
        chunks.append(cleaned[start:end].strip())
        if end >= len(cleaned):
            break
        start = max(0, end - overlap)
    return chunks


async def run_scope_pipeline(
    project_name: str,
    meeting_label: str,
    transcript: str,
    version_num: int,
    hourly_rate_usd: float = 85.0,
    baseline_bundle: ProjectVersionBundle | None = None,
    model_override: str | None = None,
) -> ProjectVersionBundle:
    t0 = time.perf_counter()
    fast_model = model_override or os.getenv("FAST_MODEL", "openai/gpt-oss-120b").strip()
    lead_model = model_override or os.getenv("SMART_MODEL", "qwen/qwen3.8-27b").strip()
    total_cost = 0.0

    # AGENT 1: Staged Transcript Analyst
    chunks = chunk_transcript(transcript)
    partial_extractions: list[str] = []

    for idx, chunk in enumerate(chunks, start=1):
        txt, in_t, out_t = await _call_agent(
            fast_model,
            "You are Agent 1 (Transcript Analyst). Extract explicit client requirements, deadlines, "
            "open questions, and client commitments from this transcript segment. "
            "Preserve speaker names and exact quotes/timestamps as source_passage.",
            f"Project: {project_name} | Segment {idx}/{len(chunks)}:\n\n{chunk}",
            json_mode=False,
        )
        total_cost += _calc_cost(fast_model, in_t, out_t)
        partial_extractions.append(txt)

    merge_txt, in_t, out_t = await _call_agent(
        lead_model,
        "Merge extracted transcript notes into a deduplicated JSON object with key 'requirements'.\n"
        "If updating an existing baseline, reuse matching REQ-00X IDs where appropriate and assign new REQ-00X IDs for new items.\n"
        "Return ONLY valid JSON matching:\n"
        '{"requirements":[{"req_id":"REQ-001","title":"short title","description":"clear requirement",'
        '"source_passage":"[timestamp] Speaker: exact quote","status":"confirmed",'
        '"priority":"must_have","is_inferred":false,'
        '"acceptance_criteria":"verifiable condition","dependencies":["dep1"]}]}',
        f"Extracted Notes:\n{chr(10).join(partial_extractions)}\n\n"
        + (
            f"Previous Approved Baseline Requirements:\n{json.dumps([r.model_dump() for r in baseline_bundle.requirements], indent=2)}"
            if baseline_bundle
            else "No prior baseline."
        ),
        json_mode=True,
    )
    total_cost += _calc_cost(lead_model, in_t, out_t)
    merge_parsed = _extract_json(merge_txt)
    raw_reqs = merge_parsed["requirements"] if isinstance(merge_parsed, dict) else merge_parsed
    requirements = [RequirementItem.model_validate(r) for r in raw_reqs]

    # AGENT 2: Product Feasibility Agent (calls Task 1 Knowledge Brain API!)
    feasibility_list: list[FeasibilityResult] = []
    for req in requirements:
        kb_resp = await check_product_capability(
            question=f"Does Brilliant Directories natively support: {req.title} — {req.description}?",
            context=f"Project: {project_name}",
        )
        cited_urls = [s.get("url", "") for s in kb_resp.get("sources", []) if s.get("url")]

        f_txt, in_t, out_t = await _call_agent(
            fast_model,
            "You are Agent 2 (Product Feasibility Agent). Classify whether the requested requirement can be solved "
            "using existing Brilliant Directories settings or needs custom development, based on the Knowledge Brain response.\n"
            "Return ONLY valid JSON:\n"
            '{"classification":"existing_config","recommendation":"1-2 sentences explaining built-in setting vs custom code needed"}\n'
            "Allowed classification values: existing_config, existing_with_limitation, custom_dev, needs_clarification.",
            f"Requirement ({req.req_id}): {req.title} — {req.description}\n"
            f"Knowledge Brain Status: {kb_resp['status']}\n"
            f"Knowledge Brain Answer: {kb_resp['answer']}",
            json_mode=True,
        )
        total_cost += _calc_cost(fast_model, in_t, out_t)
        f_json = _extract_json(f_txt)
        feasibility_list.append(
            FeasibilityResult(
                req_id=req.req_id,
                classification=f_json["classification"],
                kb_status=kb_resp["status"],
                kb_summary=kb_resp["answer"][:400],
                cited_urls=cited_urls,
                recommendation=f_json["recommendation"],
            )
        )

    # AGENT 3: Scope of Work Agent
    scope_txt, in_t, out_t = await _call_agent(
        lead_model,
        "You are Agent 3 (Scope of Work Agent). Produce a crisp, commercially safe Scope of Work.\n"
        "Return ONLY valid JSON matching:\n"
        '{"project_objective":"...","current_problem":"...","agreed_requirements":["..."],'
        '"proposed_solution":"...","deliverables":["..."],"explicit_exclusions":["..."],'
        '"assumptions_and_dependencies":["..."],"acceptance_criteria":["..."],'
        '"client_responsibilities":["..."],"open_questions_and_risks":["..."]}',
        f"Project: {project_name}\n"
        f"Requirements: {json.dumps([r.model_dump() for r in requirements], indent=2)}\n"
        f"Feasibility Results: {json.dumps([f.model_dump() for f in feasibility_list], indent=2)}",
        json_mode=True,
    )
    total_cost += _calc_cost(lead_model, in_t, out_t)
    scope_of_work = ScopeOfWork.model_validate(_extract_json(scope_txt))

    # AGENT 4: Developer Estimation Agent
    est_txt, in_t, out_t = await _call_agent(
        lead_model,
        "You are Agent 4 (Senior Technical Estimation Agent). Break every in-scope requirement into realistic engineering tasks.\n"
        "Return ONLY a valid JSON object with key 'estimates' matching:\n"
        '{"estimates":[{"task_id":"TSK-01","req_id":"REQ-001","task_name":"...","category":"Configuration",'
        '"low_hours":2.0,"likely_hours":3.5,"high_hours":5.0,"reasoning":"...","assumptions":"..."}]}',
        f"Requirements: {json.dumps([r.model_dump() for r in requirements], indent=2)}\n"
        f"Feasibility: {json.dumps([f.model_dump() for f in feasibility_list], indent=2)}",
        json_mode=True,
    )
    total_cost += _calc_cost(lead_model, in_t, out_t)
    est_parsed = _extract_json(est_txt)
    raw_ests = est_parsed["estimates"] if isinstance(est_parsed, dict) else est_parsed
    estimates = [TaskEstimate.model_validate(t) for t in raw_ests]

    low_sum = round(sum(t.low_hours for t in estimates), 1)
    likely_sum = round(sum(t.likely_hours for t in estimates), 1)
    high_sum = round(sum(t.high_hours for t in estimates), 1)
    likely_cost = round(likely_sum * hourly_rate_usd, 2)

    # Optional: Baseline Scope-Diff Comparison if follow-up meeting
    diff_report: ScopeDiffReport | None = None
    if baseline_bundle is not None:
        diff_txt, in_t, out_t = await _call_agent(
            lead_model,
            "You compare a follow-up meeting's requirements against an APPROVED baseline scope.\n"
            "Identify every item that was 'added', 'modified', 'removed', or is 'out_of_scope' requiring extra quotation.\n"
            "Return ONLY valid JSON matching:\n"
            '{"baseline_version":1,"summary":"...","deadline_change":"or null",'
            '"changes":[{"change_type":"added","req_id":"REQ-00X",'
            '"title":"...","details":"...","impact_on_estimate":"...","requires_extra_quote":true}]}',
            f"APPROVED BASELINE (v{baseline_bundle.version}):\n"
            f"Requirements: {json.dumps([r.model_dump() for r in baseline_bundle.requirements], indent=2)}\n"
            f"Baseline Likely Hours: {baseline_bundle.total_likely_hours}h\n\n"
            f"NEW FOLLOW-UP EXTRACTION (v{version_num}):\n"
            f"Requirements: {json.dumps([r.model_dump() for r in requirements], indent=2)}\n"
            f"New Likely Hours: {likely_sum}h",
            json_mode=True,
        )
        total_cost += _calc_cost(lead_model, in_t, out_t)
        diff_data = _extract_json(diff_txt)
        diff_data["baseline_version"] = baseline_bundle.version
        diff_report = ScopeDiffReport.model_validate(diff_data)

    # AGENT 5: Client Proposal Synthesizer
    proposal_md, in_t, out_t = await _call_agent(
        lead_model,
        "You are Agent 5 (Senior Tech Consultant Proposal Writer). Write a clear, persuasive, client-ready Markdown proposal.\n"
        "Include: Executive Summary, Problem & Proposed Solution, Scope & Deliverables, Effort & Pricing Summary, "
        "Client Responsibilities, Exclusions & Open Questions, and Next Steps.",
        f"Project: {project_name} ({meeting_label})\n"
        f"Scope of Work: {scope_of_work.model_dump_json(indent=2)}\n"
        f"Hours: Low={low_sum}h, Likely={likely_sum}h, High={high_sum}h @ ${hourly_rate_usd}/hr = ${likely_cost}\n"
        + (f"Scope Diff vs Baseline: {diff_report.model_dump_json(indent=2)}" if diff_report else ""),
        json_mode=False,
    )
    total_cost += _calc_cost(lead_model, in_t, out_t)

    latency_ms = int((time.perf_counter() - t0) * 1000)
    return ProjectVersionBundle(
        version=version_num,
        meeting_label=meeting_label,
        created_at=datetime.now(timezone.utc).isoformat(),
        approved=False,
        requirements=requirements,
        feasibility=feasibility_list,
        scope_of_work=scope_of_work,
        estimates=estimates,
        total_low_hours=low_sum,
        total_likely_hours=likely_sum,
        total_high_hours=high_sum,
        hourly_rate_usd=hourly_rate_usd,
        estimated_likely_cost_usd=likely_cost,
        client_proposal_markdown=proposal_md,
        diff_from_baseline=diff_report,
        model_used=f"{fast_model}+{lead_model}",
        latency_ms=latency_ms,
        cost_usd=round(total_cost, 6),
    )



