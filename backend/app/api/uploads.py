from fastapi import APIRouter, HTTPException, UploadFile, File

from backend.app.services.upload_service import UploadBusyError, UploadDeletionError, upload_service


router = APIRouter(prefix="/uploads", tags=["Secure Uploads"])


async def _validation_record(upload_id: str):
    try:
        return await upload_service.validate(upload_id)
    except UploadBusyError:
        raise HTTPException(status_code=409, detail={
            "error": "upload_busy", "message": "Retry after the current upload operation finishes.",
        }) from None


@router.post("", status_code=202)
async def create_upload(file: UploadFile = File(...)):
    result = await upload_service.upload(file)
    status_code = result.pop("status_code")
    if status_code >= 400:
        raise HTTPException(status_code=status_code, detail=result["body"])
    return result["body"]


@router.get("/{upload_id}")
def get_upload(upload_id: str):
    record = upload_service.get(upload_id)
    if record is None:
        raise HTTPException(status_code=404, detail={"error": "not_found", "message": "Upload was not found."})
    return record


@router.get("/{upload_id}/metadata")
async def get_upload_metadata(upload_id: str):
    record = await _validation_record(upload_id)
    if record is None:
        raise HTTPException(status_code=404, detail={"error": "not_found", "message": "Upload was not found."})
    if record["status"] != "validated":
        raise HTTPException(
            status_code=422,
            detail={"error": "validation_failed", "validation": record["validation"]},
        )
    metadata = dict(record["metadata"])
    metadata["upload_id"] = upload_id
    metadata["original_filename"] = record["original_filename"]
    return metadata


@router.get("/{upload_id}/validation")
async def get_upload_validation(upload_id: str):
    record = await _validation_record(upload_id)
    if record is None:
        raise HTTPException(status_code=404, detail={"error": "not_found", "message": "Upload was not found."})
    return {
        "upload_id": upload_id,
        "status": record["status"],
        "validation": record["validation"],
    }


@router.delete("/{upload_id}", status_code=204)
def delete_upload(upload_id: str):
    try:
        deleted = upload_service.delete(upload_id)
    except UploadBusyError:
        raise HTTPException(status_code=409, detail={
            "error": "upload_busy", "message": "Retry after the current upload operation finishes.",
        }) from None
    except UploadDeletionError:
        raise HTTPException(status_code=503, detail={
            "error": "upload_delete_failed", "message": "The upload could not be removed. Try again later.",
        }) from None
    if not deleted:
        raise HTTPException(status_code=404, detail={"error": "not_found", "message": "Upload was not found."})
    return None
