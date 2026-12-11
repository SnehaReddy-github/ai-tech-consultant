from contextlib import asynccontextmanager
from pathlib import Path
from apscheduler.schedulers.asyncio import AsyncIOScheduler
from fastapi import BackgroundTasks, FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from app.config import settings
from app.crawler import run_ingestion
from app.database import get_conn, init_db, utc_now_iso
from app.rag import QueryResponse, answer_question
from app.retriever import retriever

scheduler = AsyncIOScheduler()


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    # Daily incremental check at 02:00 UTC
    scheduler.add_job(run_ingestion, "cron", hour=2, minute=0, id="daily_sitemap_sync", replace_existing=True)
    scheduler.start()
    yield
    scheduler.shutdown(wait=False)


app = FastAPI(
    title="AI Tech Consultant — Knowledge Brain API (Task 1)",
    description=(
        "Shared product memory service built on the Brilliant Directories Solution Center. "
        "Supports hybrid text + screenshot RAG, daily sitemap sync, citations, and human escalations."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def verify_api_key(x_api_key: str | None) -> None:
    if settings.kb_api_key and x_api_key and x_api_key != settings.kb_api_key:
        raise HTTPException(status_code=401, detail="Invalid X-API-Key")


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=2000)
    context: str | None = Field(default=None, max_length=2000)
    top_k: int = Field(default=6, ge=1, le=15)
    model_override: str | None = None
    auto_escalate: bool = True


class IngestionRequest(BaseModel):
    limit: int | None = Field(default=None, ge=1, le=2000)
    include_images: bool = True
    background: bool = False


class ResolveEscalationRequest(BaseModel):
    expert_answer: str = Field(..., min_length=5, max_length=4000)
    source_url: str | None = None


@app.get("/", include_in_schema=False)
async def serve_ui():
    static_file = Path(__file__).parent / "static" / "index.html"
    return FileResponse(static_file)


@app.get("/health")
async def health():
    with get_conn() as conn:
        active_chunks = conn.execute("SELECT COUNT(*) AS c FROM chunks WHERE is_active = 1").fetchone()["c"]
        indexed_pages = conn.execute(
            "SELECT COUNT(*) AS c FROM crawl_manifest WHERE status = 'completed'"
        ).fetchone()["c"]
        open_escalations = conn.execute(
            "SELECT COUNT(*) AS c FROM escalations WHERE status = 'open'"
        ).fetchone()["c"]
    return {
        "status": "ok",
        "service": "knowledge-brain",
        "indexed_pages": indexed_pages,
        "active_chunks": active_chunks,
        "open_escalations": open_escalations,
    }


@app.post("/query", response_model=QueryResponse)
async def query_kb(req: QueryRequest, x_api_key: str | None = Header(default=None)):
    verify_api_key(x_api_key)
    try:
        return await answer_question(
            question=req.question,
            context=req.context,
            top_k=req.top_k,
            model_override=req.model_override,
            auto_escalate=req.auto_escalate,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Knowledge query failed: {exc}") from exc


@app.post("/ingestion/run")
async def trigger_ingestion(
    req: IngestionRequest,
    background_tasks: BackgroundTasks,
    x_api_key: str | None = Header(default=None),
):
    verify_api_key(x_api_key)
    if req.background:
        background_tasks.add_task(run_ingestion, req.limit, req.include_images)
        return {"status": "started_in_background", "limit": req.limit, "include_images": req.include_images}
    result = await run_ingestion(limit=req.limit, include_images=req.include_images)
    return {"status": "completed", **result}


@app.get("/ingestion/status")
async def ingestion_status():
    with get_conn() as conn:
        runs = [dict(r) for r in conn.execute("SELECT * FROM ingestion_runs ORDER BY id DESC LIMIT 5").fetchall()]
        counts = {
            r["status"]: r["c"]
            for r in conn.execute("SELECT status, COUNT(*) AS c FROM crawl_manifest GROUP BY status").fetchall()
        }
    return {"manifest_counts": counts, "recent_runs": runs}


@app.get("/escalations")
async def list_escalations(status: str | None = None):
    with get_conn() as conn:
        if status:
            rows = conn.execute("SELECT * FROM escalations WHERE status = ? ORDER BY id DESC", (status,)).fetchall()
        else:
            rows = conn.execute("SELECT * FROM escalations ORDER BY id DESC LIMIT 50").fetchall()
    return {"escalations": [dict(r) for r in rows]}


@app.post("/escalations/{escalation_id}/resolve")
async def resolve_escalation(
    escalation_id: int,
    req: ResolveEscalationRequest,
    x_api_key: str | None = Header(default=None),
):
    verify_api_key(x_api_key)
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM escalations WHERE id = ?", (escalation_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Escalation not found")
        conn.execute(
            '''
            UPDATE escalations
            SET status = 'resolved', expert_answer = ?, expert_source_url = ?, resolved_at = ?
            WHERE id = ?
            ''',
            (req.expert_answer, req.source_url, utc_now_iso(), escalation_id),
        )
    chunk_id = retriever.index_expert_resolution(
        escalation_id=escalation_id,
        question=row["question"],
        answer=req.expert_answer,
        source_url=req.source_url,
    )
    return {"status": "resolved", "escalation_id": escalation_id, "indexed_chunk_id": chunk_id}
