"""AI explanations (optional) and the Excel export."""

from __future__ import annotations

from fastapi import APIRouter
from fastapi.responses import Response

from pricelab.api.common import errors
from pricelab.api.deps import Services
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
def get_explain_status(services: Services) -> ExplainStatus:
    return services.explain_status()


@router.put(
    "/explain/settings",
    operation_id="update_explain_settings",
    response_model=ExplainStatus,
    summary="Change the Claude model or the session spending cap",
    responses=errors(422),
)
def update_explain_settings(settings: ExplainSettings, services: Services) -> ExplainStatus:
    return services.update_explain_settings(settings)


@router.post(
    "/explain/estimate",
    operation_id="estimate_explanation",
    response_model=ExplainEstimate,
    summary="Estimated cost of explaining a page (no API call is made)",
    responses=errors(404, 409),
)
def estimate_explanation(request: ExplainRequest, services: Services) -> ExplainEstimate:
    return services.estimate_explanation(request)


@router.post(
    "/explain",
    operation_id="explain",
    response_model=ExplainResponse,
    summary="Plain-language explanation of a page's latest result (English or Georgian)",
    responses=errors(402, 404, 409, 502, 503),
)
def explain(request: ExplainRequest, services: Services) -> ExplainResponse:
    return services.explain(request)


@router.get(
    "/datasets/{dataset_id}/export/manifest",
    operation_id="get_export_manifest",
    response_model=ExportManifest,
    summary="Which sheets the Excel export will contain",
    responses=errors(404),
)
def get_export_manifest(dataset_id: str, services: Services) -> ExportManifest:
    return services.export_manifest(dataset_id)


@router.get(
    "/datasets/{dataset_id}/export.xlsx",
    operation_id="download_export",
    response_class=Response,
    summary="Download every available result as one Excel workbook",
    responses={200: {"content": {XLSX_MEDIA_TYPE: {}}, "description": "The workbook"}}
    | errors(404),
)
def download_export(dataset_id: str, services: Services) -> Response:
    filename, content = services.export_workbook(dataset_id)
    return Response(
        content=content,
        media_type=XLSX_MEDIA_TYPE,
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )
