from datetime import datetime, timezone
from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from app.agents import run_scope_pipeline
from app.database import get_latest_approved_baseline, load_projects, save_projects

app = FastAPI(
    title="AI Tech Consultant — Meeting to Scope of Work (Task 3)",
    description="Multi-agent transcript analyzer, Task 1 feasibility checker, scope/estimate generator, baseline diff & human approval gate.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

TRANSCRIPTS_DIR = Path(__file__).resolve().parents[1] / "transcripts"


class AnalyzeTranscriptRequest(BaseModel):
    project_id: str = Field(..., min_length=2, max_length=60)
    project_name: str = Field(..., min_length=2, max_length=120)
    meeting_label: str = Field(..., min_length=2, max_length=120)
    transcript: str = Field(..., min_length=20)
    hourly_rate_usd: float = Field(default=85.0, gt=0, le=1000)


class ApproveVersionRequest(BaseModel):
    reviewer_name: str = Field(..., min_length=2, max_length=80)


@app.get("/", include_in_schema=False)
async def serve_ui():
    return FileResponse(Path(__file__).parent / "static" / "index.html")


@app.get("/health")
async def health():
    state = load_projects()
    return {
        "status": "ok",
        "service": "meeting-to-scope",
        "project_count": len(state["projects"]),
    }


@app.get("/api/sample-transcripts")
async def list_sample_transcripts():
    items = []
    if TRANSCRIPTS_DIR.exists():
        for f in sorted(TRANSCRIPTS_DIR.glob("*.txt")):
            items.append({"filename": f.name, "content": f.read_text(encoding="utf-8")})
    return {"transcripts": items}


@app.get("/api/projects")
async def list_projects():
    return load_projects()


@app.post("/api/projects/analyze")
async def analyze_transcript(req: AnalyzeTranscriptRequest):
    state = load_projects()
    proj = state["projects"].setdefault(
        req.project_id,
        {"project_id": req.project_id, "project_name": req.project_name, "versions": []},
    )
    proj["project_name"] = req.project_name
    version_num = len(proj["versions"]) + 1
    baseline = get_latest_approved_baseline(proj)

    try:
        bundle = await run_scope_pipeline(
            project_name=req.project_name,
            meeting_label=req.meeting_label,
            transcript=req.transcript,
            version_num=version_num,
            hourly_rate_usd=req.hourly_rate_usd,
            baseline_bundle=baseline,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Multi-agent pipeline failed: {exc}") from exc

    proj["versions"].append(bundle.model_dump())
    save_projects(state)
    return {"project": proj, "latest_version": bundle.model_dump()}


@app.post("/api/projects/{project_id}/versions/{version}/approve")
async def approve_version(project_id: str, version: int, req: ApproveVersionRequest):
    state = load_projects()
    proj = state["projects"].get(project_id)
    if not proj:
        raise HTTPException(status_code=404, detail="Project not found")

    target = next((v for v in proj["versions"] if v["version"] == version), None)
    if not target:
        raise HTTPException(status_code=404, detail="Version not found")

    target["approved"] = True
    target["approved_by"] = req.reviewer_name
    target["approved_at"] = datetime.now(timezone.utc).isoformat()
    save_projects(state)
    return {"status": "approved", "project_id": project_id, "version": version, "approved_by": req.reviewer_name}
