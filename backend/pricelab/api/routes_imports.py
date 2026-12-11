"""Uploading files and importing them as a dataset; sample real datasets.

Import flow: upload each file (`POST /imports/files`, one per table), review the guessed column
mapping, check it (`POST /imports/validate`), then create the dataset (`POST /imports/commit`).
"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, File, Form, Query, UploadFile, status

from pricelab.api.common import errors
from pricelab.api.deps import Services
from pricelab.schema import (
    DatasetSummary,
    ImportFilePreview,
    ImportRequest,
    JobStatus,
    SampleInfo,
    TableInfo,
    TableName,
    ValidationReport,
)

router = APIRouter(tags=["imports"])


@router.get(
    "/imports/schema",
    operation_id="get_import_schema",
    response_model=list[TableInfo],
    summary="The tables and columns an upload can map to",
)
def get_import_schema(services: Services) -> list[TableInfo]:
    return services.import_schema()


@router.post(
    "/imports/files",
    operation_id="upload_import_file",
    response_model=ImportFilePreview,
    status_code=status.HTTP_201_CREATED,
    summary="Upload a CSV/XLSX/XLS file for one table; returns a preview and a guessed mapping",
    responses=errors(422),
)
def upload_import_file(
    services: Services,
    file: Annotated[UploadFile, File(description="CSV, XLSX or XLS file.")],
    table: Annotated[TableName, Form(description="Which table this file holds.")],
    sheet: Annotated[str | None, Form(description="Excel sheet to read (default: first).")] = None,
) -> ImportFilePreview:
    content = file.file.read()
    return services.upload(file.filename or "upload", content, table, sheet)


@router.get(
    "/imports/files/{file_id}",
    operation_id="preview_import_file",
    response_model=ImportFilePreview,
    summary="Re-read an uploaded file, e.g. with another sheet or as another table",
    responses=errors(404, 422),
)
def preview_import_file(
    file_id: str,
    services: Services,
    table: Annotated[TableName, Query()],
    sheet: Annotated[str | None, Query()] = None,
) -> ImportFilePreview:
    return services.preview_upload(file_id, table, sheet)


@router.post(
    "/imports/validate",
    operation_id="validate_import",
    response_model=ValidationReport,
    summary="Apply the mappings and return the data-quality report (saves nothing)",
    responses=errors(404, 422),
)
def validate_import(request: ImportRequest, services: Services) -> ValidationReport:
    return services.validate_import(request)


@router.post(
    "/imports/commit",
    operation_id="commit_import",
    response_model=DatasetSummary,
    status_code=status.HTTP_201_CREATED,
    summary="Create a dataset from the mapped files (fails if validation has errors)",
    responses=errors(404, 422),
)
def commit_import(request: ImportRequest, services: Services) -> DatasetSummary:
    return services.commit_import(request)


@router.get(
    "/samples",
    operation_id="list_samples",
    response_model=list[SampleInfo],
    summary="Sample real datasets and whether they are available locally",
)
def list_samples(services: Services) -> list[SampleInfo]:
    return services.samples()


@router.post(
    "/samples/{sample_id}/load",
    operation_id="load_sample",
    response_model=JobStatus,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Start a job that loads a sample dataset (downloading it if needed)",
    responses=errors(404),
)
def load_sample(sample_id: str, services: Services) -> JobStatus:
    return services.start_sample(sample_id)
