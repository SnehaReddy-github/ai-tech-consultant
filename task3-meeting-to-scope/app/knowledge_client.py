import os
from pathlib import Path
import httpx
from dotenv import load_dotenv

ROOT_ENV = Path(__file__).resolve().parents[2] / ".env"
load_dotenv(ROOT_ENV)

KB_API_URL = os.getenv("KB_API_URL", "http://localhost:8001")
KB_API_KEY = os.getenv("KB_API_KEY", "local-dev-secret-key")


async def check_product_capability(question: str, context: str = "") -> dict:
    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.post(
                f"{KB_API_URL}/query",
                headers={"X-API-Key": KB_API_KEY},
                json={
                    "question": question,
                    "context": context or None,
                    "top_k": 5,
                    "auto_escalate": True,
                },
            )
            if resp.status_code != 200:
                return {
                    "available": False,
                    "status": "service_unavailable",
                    "answer": f"Knowledge Brain returned HTTP {resp.status_code}",
                    "sources": [],
                }
            data = resp.json()
            return {
                "available": True,
                "status": data.get("status", "insufficient_evidence"),
                "answer": data.get("answer", ""),
                "sources": data.get("sources", []),
            }
    except Exception as exc:
        return {
            "available": False,
            "status": "service_unavailable",
            "answer": f"Knowledge Brain unavailable: {exc}",
            "sources": [],
        }
