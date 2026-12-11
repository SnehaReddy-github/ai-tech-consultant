import json
from pathlib import Path
from app.schemas import ProjectVersionBundle

DATA_FILE = Path(__file__).resolve().parents[1] / "data" / "projects_state.json"


def load_projects() -> dict:
    DATA_FILE.parent.mkdir(parents=True, exist_ok=True)
    if not DATA_FILE.exists():
        initial = {"projects": {}}
        save_projects(initial)
        return initial
    return json.loads(DATA_FILE.read_text(encoding="utf-8"))


def save_projects(state: dict) -> None:
    DATA_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = DATA_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
    tmp.replace(DATA_FILE)


def get_latest_approved_baseline(project_dict: dict) -> ProjectVersionBundle | None:
    versions = project_dict.get("versions", [])
    approved = [ProjectVersionBundle.model_validate(v) for v in versions if v.get("approved")]
    return approved[-1] if approved else None
