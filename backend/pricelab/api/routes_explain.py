"""AI explanations (optional) and the Excel export."""

from __future__ import annotations

from io import BytesIO

from fastapi import APIRouter
from fastapi.responses import Response
from openpyxl import Workbook

from pricelab.api.common import errors
from pricelab.api.examples import example
from pricelab.schema import (
    ExplainEstimate,
    ExplainRequest,
    ExplainResponse,
    ExplainSettings,
    ExplainStatus,
    ExportManifest,
)

router = APIRouter(tags=["explain & export"])

XLSX_MEDIA_TYPE = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"


@router.get(
    "/explain/status",
    operation_id="get_explain_status",
    response_model=ExplainStatus,
    summary="Whether AI explanations are available, the model and the session spend",
)
def get_explain_status() -> ExplainStatus:
    return example("get_explain_status")


@router.put(
    "/explain/settings",
    operation_id="update_explain_settings",
    response_model=ExplainStatus,
    summary="Change the Claude model or the session spending cap",
    responses=errors(422),
)
def update_explain_settings(settings: ExplainSettings) -> ExplainStatus:
    return example("update_explain_settings")


@router.post(
    "/explain/estimate",
    operation_id="estimate_explanation",
    response_model=ExplainEstimate,
    summary="Estimated cost of explaining a page (no API call is made)",
    responses=errors(404, 409),
)
def estimate_explanation(request: ExplainRequest) -> ExplainEstimate:
    return example("estimate_explanation")


@router.post(
    "/explain",
    operation_id="explain",
    response_model=ExplainResponse,
    summary="Plain-language explanation of a page's latest result (English or Georgian)",
    responses=errors(402, 404, 409, 502, 503),
)
def explain(request: ExplainRequest) -> ExplainResponse:
    return example("explain")


@router.get(
    "/datasets/{dataset_id}/export/manifest",
    operation_id="get_export_manifest",
    response_model=ExportManifest,
    summary="Which sheets the Excel export will contain",
    responses=errors(404),
)
def get_export_manifest(dataset_id: str) -> ExportManifest:
    return example("get_export_manifest")


@router.get(
    "/datasets/{dataset_id}/export.xlsx",
    operation_id="download_export",
    response_class=Response,
    summary="Download every available result as one Excel workbook",
    responses={200: {"content": {XLSX_MEDIA_TYPE: {}}, "description": "The workbook"}}
    | errors(404),
)
def download_export(dataset_id: str) -> Response:
    workbook = Workbook()
    sheet = workbook.active
    assert sheet is not None
    sheet.title = "Mock"
    sheet.append(["This is a placeholder workbook served before the real export is wired in."])
    buffer = BytesIO()
    workbook.save(buffer)
    return Response(
        content=buffer.getvalue(),
        media_type=XLSX_MEDIA_TYPE,
        headers={"Content-Disposition": 'attachment; filename="pricelab-mock.xlsx"'},
    )
