import io
from typing import Any

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile
from fastapi.responses import StreamingResponse
from starlette.concurrency import run_in_threadpool

from app.api.utils import get_current_workspace
from app.models.database.file_upload import (
    get_file_upload_by_id,
    get_files_by_user,
)
from app.services.document_search import DocumentSearchService
from app.services.file_processor import FileProcessingService
from app.services.file_storage import MAX_FILE_SIZE, FileStorageService
from app.services.job_queue import enqueue_file_processing


router = APIRouter()


@router.post("/upload")
async def upload_file(
    file: UploadFile = File(...), current_workspace=Depends(get_current_workspace)
) -> dict[str, Any]:
    """Upload a file and store it in database"""
    try:
        # Read file data
        file_data = await file.read(MAX_FILE_SIZE + 1)

        # Store file using the file storage service
        storage_result = await run_in_threadpool(
            FileStorageService.store_file,
            file_data=file_data,
            original_filename=file.filename or "unknown_file",
            user_id=current_workspace.workspace_id,
        )

        if not storage_result["success"]:
            raise HTTPException(status_code=400, detail=storage_result["error"])

        file_id = storage_result["file_id"]
        needs_processing = True
        retry_failed = False
        if storage_result.get("duplicate", False):
            uploaded = await run_in_threadpool(get_file_upload_by_id, file_id)
            if uploaded is None or uploaded.user_id != current_workspace.workspace_id:
                raise HTTPException(status_code=403, detail="Access denied")
            retry_failed = uploaded.processing_status == "failed"
            needs_processing = retry_failed or uploaded.processing_status in ("waiting", "processing")
            if not needs_processing:
                storage_result["processing_status"] = {
                    "status": uploaded.processing_status,
                    "error": uploaded.processing_error,
                }
        if needs_processing:
            job = await run_in_threadpool(
                enqueue_file_processing,
                file_id,
                current_workspace.workspace_id,
                reprocess=retry_failed,
            )
            storage_result["processing_status"] = {
                "status": "processing" if getattr(job, "status", None) == "running" else "waiting",
                "job_id": job.job_id,
            }

        return {
            "success": True,
            "file_id": file_id,
            "filename": storage_result["filename"],
            "file_size": storage_result.get("file_size", 0),
            "mime_type": storage_result.get("mime_type", ""),
            "duplicate": storage_result.get("duplicate", False),
            "processing_status": storage_result.get("processing_status", {}),
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"File upload failed: {str(e)}") from e


@router.get("/")
def list_files(
    skip: int = Query(0, ge=0),
    limit: int = Query(100, ge=1, le=1000),
    search: str | None = Query(None),
    file_type: str | None = Query(None),
    current_workspace=Depends(get_current_workspace),
) -> dict[str, Any]:
    """List uploaded files with filtering and pagination"""
    try:
        files = get_files_by_user(current_workspace.workspace_id, skip=skip, limit=limit)

        # Apply search filter if provided
        if search:
            search_lower = search.lower()
            files = [
                f
                for f in files
                if search_lower in f.filename.lower() or search_lower in f.original_filename.lower()
            ]

        # Apply file type filter if provided
        if file_type:
            files = [f for f in files if f.mime_type.startswith(file_type)]

        return {
            "success": True,
            "files": [
                {
                    "file_id": f.file_id,
                    "filename": f.filename,
                    "original_filename": f.original_filename,
                    "file_size": f.file_size,
                    "mime_type": f.mime_type,
                    "upload_date": f.upload_date.isoformat() if f.upload_date else None,
                    "is_processed": f.is_processed,
                    "processing_status": f.processing_status,
                    "processing_error": f.processing_error if f.processing_status not in ("waiting", "processing") else None,
                }
                for f in files
            ],
            "total": len(files),
            "skip": skip,
            "limit": limit,
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to list files: {str(e)}") from e


@router.get("/{file_id}")
def get_file_metadata(
    file_id: int, current_workspace=Depends(get_current_workspace)
) -> dict[str, Any]:
    """Get file metadata by ID"""
    try:
        file_info = FileStorageService.get_file_info(file_id)
        if not file_info:
            raise HTTPException(status_code=404, detail="File not found")

        if file_info["user_id"] != current_workspace.workspace_id:
            raise HTTPException(status_code=403, detail="Access denied")

        return {"success": True, **file_info}

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to get file metadata: {str(e)}") from e


@router.get("/{file_id}/download")
def download_file(file_id: int, current_workspace=Depends(get_current_workspace)):
    """Download the original file"""
    try:
        file_upload = get_file_upload_by_id(file_id)
        if not file_upload:
            raise HTTPException(status_code=404, detail="File not found")

        if file_upload.user_id != current_workspace.workspace_id:
            raise HTTPException(status_code=403, detail="Access denied")

        # Create file stream
        io.BytesIO(file_upload.file_data)

        return StreamingResponse(
            io.BytesIO(file_upload.file_data),
            media_type=file_upload.mime_type,
            headers={
                "Content-Disposition": f'attachment; filename="{file_upload.original_filename}"',
                "Content-Length": str(file_upload.file_size),
            },
        )

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"File download failed: {str(e)}") from e


@router.get("/{file_id}/content")
def get_file_content(
    file_id: int, current_workspace=Depends(get_current_workspace)
) -> dict[str, Any]:
    """Get extracted text content"""
    try:
        file_upload = get_file_upload_by_id(file_id)
        if not file_upload:
            raise HTTPException(status_code=404, detail="File not found")

        if file_upload.user_id != current_workspace.workspace_id:
            raise HTTPException(status_code=403, detail="Access denied")

        return {
            "success": True,
            "file_id": file_upload.file_id,
            "filename": file_upload.filename,
            "is_processed": file_upload.is_processed,
            "processing_error": file_upload.visible_error,
            "processing_status": file_upload.processing_status,
            "extracted_text": file_upload.searchable_text,
            "text_length": len(file_upload.searchable_text or ""),
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to get file content: {str(e)}") from e


@router.delete("/{file_id}")
def delete_file(file_id: int, current_workspace=Depends(get_current_workspace)) -> dict[str, Any]:
    """Delete a file and its metadata"""
    try:
        delete_result = FileStorageService.delete_file(file_id, current_workspace.workspace_id)

        if not delete_result["success"]:
            if "not found" in delete_result["error"].lower():
                raise HTTPException(status_code=404, detail=delete_result["error"])
            else:
                raise HTTPException(status_code=403, detail=delete_result["error"])

        return delete_result

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"File deletion failed: {str(e)}") from e


@router.post("/{file_id}/reprocess")
def reprocess_file(
    file_id: int, force: bool = Query(False), current_workspace=Depends(get_current_workspace)
) -> dict[str, Any]:
    """Reprocess a file (useful if processing failed or needs updating)"""
    try:
        # Check if the file belongs to the local workspace.
        file_upload = get_file_upload_by_id(file_id)
        if not file_upload:
            raise HTTPException(status_code=404, detail="File not found")

        if file_upload.user_id != current_workspace.workspace_id:
            raise HTTPException(status_code=403, detail="Access denied")

        # Reprocess the file
        job = enqueue_file_processing(
            file_id, current_workspace.workspace_id, reprocess=True, force=force
        )
        processing_result = {
            "status": "processing" if job.status == "running" else "waiting",
            "job_id": job.job_id,
        }

        return {"success": True, "file_id": file_id, "processing_result": processing_result}

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"File reprocessing failed: {str(e)}") from e


@router.get("/{file_id}/status")
def get_processing_status(
    file_id: int, current_workspace=Depends(get_current_workspace)
) -> dict[str, Any]:
    """Get the current processing status of a file"""
    try:
        # Check if the file belongs to the local workspace.
        file_upload = get_file_upload_by_id(file_id)
        if not file_upload:
            raise HTTPException(status_code=404, detail="File not found")

        if file_upload.user_id != current_workspace.workspace_id:
            raise HTTPException(status_code=403, detail="Access denied")

        # Get processing status
        status_result = FileProcessingService.get_processing_status(file_id)

        return {"success": True, **status_result}

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Failed to get processing status: {str(e)}"
        ) from e


@router.post("/search")
def search_files(
    query: str = Query(..., min_length=1),
    skip: int = Query(0, ge=0),
    limit: int = Query(100, ge=1, le=1000),
    current_workspace=Depends(get_current_workspace),
) -> dict[str, Any]:
    """Search files by content and metadata"""
    try:
        matching_files = DocumentSearchService.search(
            user_id=current_workspace.workspace_id,
            query=query,
            limit=min(1000, skip + limit),
        )
        paginated_files = matching_files[skip : skip + limit]

        return {
            "success": True,
            "files": paginated_files,
            "total_matches": len(matching_files),
            "skip": skip,
            "limit": limit,
            "query": query,
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Search failed: {str(e)}") from e
