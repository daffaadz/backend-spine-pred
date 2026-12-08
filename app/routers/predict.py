import io
import logging
from typing import Literal
import pandas as pd
from fastapi import APIRouter, HTTPException, Query, UploadFile, File, status

from app.schemas import (
    PredictRequest,
    PredictResponse,
    BatchPredictResponse,
    PredictionHistoryResponse,
)
from app.services.ml_service import ml_service
from app.services.history_service import history_service
from app.config import MAX_UPLOAD_SIZE_BYTES

logger = logging.getLogger("spine_health.router.predict")

router = APIRouter(prefix="/api/predict", tags=["Prediction"])

@router.post(
    "",
    response_model=PredictResponse,
    summary="Run inference on 6 spinopelvic features",
    description="Accepts 6 biomechanical angles/distances from manual input or landmark calculation, returns predicted pathology, class probabilities, and clinical reference flags.",
)
def predict_single(
    payload: PredictRequest,
    save: bool = Query(default=True, description="Save prediction result into SQLite history"),
    source: Literal["manual", "xray"] = Query(default="manual", description="Origin of the prediction"),
):
    if not ml_service.is_loaded:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Machine Learning model is not loaded. Please verify backend startup status.",
        )
    try:
        features = payload.model_dump()
        result = ml_service.predict_single(features)
        if save:
            saved = history_service.save_prediction(features, result, source=source)
            result["history_id"] = saved["id"]
            result["created_at"] = saved["created_at"]
        return result
    except Exception as e:
        logger.error(f"Inference error: {e}")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Inference failed: {str(e)}",
        )


@router.get(
    "/history",
    response_model=PredictionHistoryResponse,
    summary="List saved Run Prediction history",
    description="Returns saved single prediction results ordered from newest to oldest.",
)
def get_prediction_history(
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
):
    return history_service.list_history(limit=limit, offset=offset)


@router.delete(
    "/history/{item_id}",
    summary="Delete a single history entry",
)
def delete_prediction_history_item(item_id: int):
    if not history_service.delete_item(item_id):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"History item {item_id} not found.",
        )
    return {"deleted": True, "id": item_id}


@router.delete(
    "/history",
    summary="Clear all saved prediction history",
)
def clear_prediction_history():
    deleted_count = history_service.clear_history()
    return {"deleted_count": deleted_count}

@router.post(
    "/batch",
    response_model=BatchPredictResponse,
    summary="Batch inference from uploaded CSV file",
    description="Processes an uploaded CSV containing the 6 required spinopelvic parameter columns and yields vectorized predictions.",
)
async def predict_batch(file: UploadFile = File(...)):
    if not ml_service.is_loaded:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Machine Learning model is not loaded. Please verify backend startup status.",
        )

    filename = file.filename or "unknown.csv"
    if not filename.lower().endswith(".csv"):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Invalid file type. Only .csv files are supported for batch inference.",
        )

    file_bytes = await file.read()
    if len(file_bytes) > MAX_UPLOAD_SIZE_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File exceeds maximum upload limit of {MAX_UPLOAD_SIZE_BYTES // (1024 * 1024)}MB.",
        )

    try:
        # Load CSV in memory
        df = pd.read_csv(io.BytesIO(file_bytes))
    except Exception as e:
        logger.warning(f"CSV parse error: {e}")
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Failed to parse CSV file: {str(e)}",
        )

    try:
        batch_result = ml_service.predict_batch(df)
        return batch_result
    except ValueError as ve:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(ve),
        )
    except Exception as e:
        logger.error(f"Batch processing error: {e}")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Batch prediction error: {str(e)}",
        )
