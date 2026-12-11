"""AI explanations (PLAN section 9), the Excel export manifest, samples and health."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from pricelab.schema.common import ApiModel, Language

ExplainPage = Literal["drivers", "best_price", "competitor_forecast", "accuracy"]


class ExplainRequest(ApiModel):
    """Explain the latest stored result of one page.

    The backend builds a compact, numbers-only summary of that result itself; raw data is never
    sent to the AI.
    """

    dataset_id: str
    page: ExplainPage
    language: Language = "en"


class ExplainEstimate(ApiModel):
    page: ExplainPage
    language: Language
    model: str
    input_tokens: int = Field(description="Estimated prompt size.")
    max_output_tokens: int
    estimated_cost_usd: float = Field(description="Upper estimate for one call.")
    cached: bool = Field(description="An identical explanation is cached: the call is free.")
    session_spent_usd: float
    session_cap_usd: float
    within_cap: bool


class ExplainResponse(ApiModel):
    text: str
    language: Language
    model: str
    cached: bool
    input_tokens: int
    output_tokens: int
    cost_usd: float = Field(description="Cost of this call (0 when served from the cache).")
    session_spent_usd: float


class ExplainStatus(ApiModel):
    available: bool
    reason: str | None = Field(
        None, description="Why explanations are unavailable (e.g. no API key)."
    )
    model: str
    session_spent_usd: float
    session_cap_usd: float


class ExplainSettings(ApiModel):
    model: str = Field(min_length=1, description="Claude model id, e.g. 'claude-opus-5-5'.")
    session_cap_usd: float = Field(ge=0, le=50)


# --------------------------------------------------------------------------- export


class ExportSheet(ApiModel):
    name: str = Field(description="Sheet name in the workbook.")
    available: bool
    reason: str | None = Field(None, description="Why the sheet is empty, e.g. 'Run Accuracy'.")


class ExportManifest(ApiModel):
    dataset_id: str
    filename: str
    sheets: list[ExportSheet]


# --------------------------------------------------------------------------- samples


class SampleInfo(ApiModel):
    id: str
    name: str
    description: str
    source_url: str
    licence: str
    redistributable: bool = Field(description="Whether the licence allows bundling a subset.")
    local: bool = Field(description="Already on disk (bundled or downloaded).")
    download_mb: float | None = Field(description="Approximate download size when not local.")
    notes: list[str] = Field(default_factory=list)


# --------------------------------------------------------------------------- health


class Health(ApiModel):
    status: Literal["ok"]
    version: str
    ai_available: bool
