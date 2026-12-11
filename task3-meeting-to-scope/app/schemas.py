from typing import Literal
from pydantic import BaseModel, Field, field_validator


class RequirementItem(BaseModel):
    req_id: str
    title: str
    description: str
    source_passage: str
    status: Literal["confirmed", "tentative", "out_of_scope", "removed"] = "confirmed"
    priority: Literal["must_have", "should_have", "optional"] = "must_have"
    is_inferred: bool = False
    acceptance_criteria: str = ""
    dependencies: list[str] = Field(default_factory=list)

    @field_validator("priority", mode="before")
    @classmethod
    def normalize_priority(cls, v: object) -> str:
        val = str(v or "must_have").strip().lower().replace("-", "_").replace(" ", "_")
        if val in {"nice_to_have", "good_to_have", "medium", "important"}:
            return "should_have"
        if val in {"could_have", "wont_have", "low", "future"}:
            return "optional"
        if val not in {"must_have", "should_have", "optional"}:
            return "must_have"
        return val

    @field_validator("status", mode="before")
    @classmethod
    def normalize_status(cls, v: object) -> str:
        val = str(v or "confirmed").strip().lower().replace("-", "_").replace(" ", "_")
        if val not in {"confirmed", "tentative", "out_of_scope", "removed"}:
            return "confirmed"
        return val


class FeasibilityResult(BaseModel):
    req_id: str
    classification: Literal["existing_config", "existing_with_limitation", "custom_dev", "needs_clarification"]
    kb_status: str
    kb_summary: str
    cited_urls: list[str] = Field(default_factory=list)
    recommendation: str

    @field_validator("classification", mode="before")
    @classmethod
    def normalize_classification(cls, v: object) -> str:
        val = str(v or "needs_clarification").strip().lower().replace("-", "_").replace(" ", "_")
        if val not in {"existing_config", "existing_with_limitation", "custom_dev", "needs_clarification"}:
            return "needs_clarification"
        return val


class ScopeOfWork(BaseModel):
    project_objective: str
    current_problem: str
    agreed_requirements: list[str]
    proposed_solution: str
    deliverables: list[str]
    explicit_exclusions: list[str]
    assumptions_and_dependencies: list[str]
    acceptance_criteria: list[str]
    client_responsibilities: list[str]
    open_questions_and_risks: list[str]


class TaskEstimate(BaseModel):
    task_id: str
    req_id: str
    task_name: str
    category: str
    low_hours: float
    likely_hours: float
    high_hours: float
    reasoning: str
    assumptions: str = ""


class ScopeDiffItem(BaseModel):
    change_type: Literal["added", "modified", "removed", "out_of_scope"]
    req_id: str
    title: str
    details: str
    impact_on_estimate: str
    requires_extra_quote: bool = False

    @field_validator("change_type", mode="before")
    @classmethod
    def normalize_change_type(cls, v: object) -> str:
        val = str(v or "modified").strip().lower().replace("-", "_").replace(" ", "_")
        if val not in {"added", "modified", "removed", "out_of_scope"}:
            return "modified"
        return val


class ScopeDiffReport(BaseModel):
    baseline_version: int
    summary: str
    deadline_change: str | None = None
    changes: list[ScopeDiffItem] = Field(default_factory=list)


class ProjectVersionBundle(BaseModel):
    version: int
    meeting_label: str
    created_at: str
    approved: bool = False
    requirements: list[RequirementItem]
    feasibility: list[FeasibilityResult]
    scope_of_work: ScopeOfWork
    estimates: list[TaskEstimate]
    total_low_hours: float
    total_likely_hours: float
    total_high_hours: float
    hourly_rate_usd: float
    estimated_likely_cost_usd: float
    client_proposal_markdown: str
    diff_from_baseline: ScopeDiffReport | None = None
    model_used: str
    latency_ms: int
    cost_usd: float
