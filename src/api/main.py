"""FastAPI application for AI Plant Doctor."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
import json
import logging
import os
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from src.ai.classification.predictor import PlantDiseasePredictor
from src.ai.preprocessing.image_validator import (
    ImageValidationError,
    MAX_IMAGE_SIZE_BYTES,
    validate_and_load_image,
)
from src.ai.vision.gemini_chat import GeminiChatService
from src.ai.vision.gemini_service import GeminiVisionService
from src.ai.vision.hybrid_router import route_analysis, should_run_classifier
from src.ai.vision.identification import reconcile
from src.ai.vision.plantnet import PlantNetService
from src.api.schemas import PlantNetEvidence
from src.ai.vision.report_generator import build_unified_report
from src.api.security import RequestGuard
from src.api.rate_limit import SlidingWindowRateLimiter
from src.api.schemas import (
    AnalyzeResponse,
    ChatRequest,
    ChatResponse,
    GrowingEnvironment,
    WeatherQueryResponse,
)
from src.knowledge_base.plant_care import get_plant_care_profile
from src.weather.open_meteo import OpenMeteoService

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FRONTEND_DIR = PROJECT_ROOT / "frontend"

public_launch = os.getenv("PLANT_DOCTOR_PUBLIC_LAUNCH") == "1"
app = FastAPI(
    title="AI Plant Doctor API",
    description="Intelligent Plant Health, Environmental Monitoring & Care System",
    version="2.0.0",
    docs_url=None if public_launch else "/docs",
    redoc_url=None if public_launch else "/redoc",
    openapi_url=None if public_launch else "/openapi.json",
)

app.add_middleware(RequestGuard)

# Load the existing trained MobileNetV3-Small classifier (38 PlantVillage classes).
predictor = PlantDiseasePredictor()
weather_service = OpenMeteoService()
plantnet_service = PlantNetService()

# Initialize Gemini services independently so a failure never blocks MobileNet or weather.
gemini_vision: GeminiVisionService | None = None
gemini_chat: GeminiChatService | None = None

try:
    gemini_vision = GeminiVisionService()
    logger.info("Gemini vision service initialized.")
except Exception as error:
    logger.warning("Gemini vision initialization failed (%s).", type(error).__name__)

try:
    gemini_chat = GeminiChatService()
    logger.info("Gemini chat service initialized.")
except Exception as error:
    logger.warning("Gemini chat initialization failed (%s).", type(error).__name__)

predict_limiter = SlidingWindowRateLimiter(max_requests=20, window_seconds=60)
chat_limiter = SlidingWindowRateLimiter(max_requests=30, window_seconds=60)
weather_limiter = SlidingWindowRateLimiter(max_requests=30, window_seconds=60)


@app.get("/", include_in_schema=False)
def home():
    index_file = FRONTEND_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=500, detail="Frontend index.html was not found.")
    return FileResponse(index_file)


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "application": "AI Plant Doctor",
        "version": "2.0.0",
        "model_loaded": predictor is not None,
        "number_of_classes": len(predictor.class_names),
        "gemini_vision_available": gemini_vision is not None,
        "gemini_chat_available": gemini_chat is not None,
        "plantnet_configured": bool(plantnet_service.key),
        "weather_service_available": weather_service is not None,
    }


@app.get("/classes")
def get_supported_classes():
    return {
        "total_classes": len(predictor.class_names),
        "classes": predictor.class_names,
    }


@app.get("/weather", response_model=WeatherQueryResponse)
async def get_weather(
    request: Request,
    latitude: float = Query(..., ge=-90.0, le=90.0),
    longitude: float = Query(..., ge=-180.0, le=180.0),
    growing_environment: GrowingEnvironment = Query("unknown"),
):
    weather_limiter.check(request)
    weather = await run_in_threadpool(
        weather_service.fetch_weather,
        latitude,
        longitude,
        growing_environment,
    )
    return WeatherQueryResponse(success=True, weather=weather)


@app.post("/predict", response_model=AnalyzeResponse)
async def predict_disease(
    request: Request,
    file: UploadFile = File(...),
    latitude: float | None = Form(default=None),
    longitude: float | None = Form(default=None),
    growing_environment: GrowingEnvironment = Form(default="unknown"),
    root_zone: Literal["unknown", "dry", "wet"] = Form(default="unknown"),
):
    predict_limiter.check(request)

    image_bytes = await file.read(MAX_IMAGE_SIZE_BYTES + 1)
    args = (file.filename, image_bytes, latitude, longitude, growing_environment, root_zone)
    if request.headers.get("accept") == "application/x-ndjson":
        return StreamingResponse(stream_analysis(args), media_type="application/x-ndjson",
                                 headers={"X-Accel-Buffering": "no"})
    return await analyze_image(*args)


async def stream_analysis(args):
    events = asyncio.Queue()

    async def run():
        try:
            result = await analyze_image(*args, progress=lambda stage: events.put_nowait({"stage": stage}))
            events.put_nowait({"result": result.model_dump(mode="json")})
        except HTTPException as error:
            events.put_nowait({"error": error.detail})
        except Exception:
            logger.exception("Streaming analysis failed.")
            events.put_nowait({"error": "Analysis failed. Please try again."})

    worker = asyncio.create_task(run())
    try:
        while True:
            event = await events.get()
            yield json.dumps(event) + "\n"
            if "stage" not in event:
                break
    finally:
        worker.cancel()
        await asyncio.gather(worker, return_exceptions=True)


async def analyze_image(
    filename: str | None,
    image_bytes: bytes,
    latitude: float | None,
    longitude: float | None,
    growing_environment: GrowingEnvironment,
    root_zone: Literal["unknown", "dry", "wet"],
    progress: Callable[[str], None] = lambda _: None,
) -> AnalyzeResponse:
    progress("Validating image…")
    try:
        validated = await run_in_threadpool(validate_and_load_image, filename, image_bytes)
    except ImageValidationError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc

    # Weather needs only the validated submission and the optional coordinates.
    async with asyncio.TaskGroup() as tasks:
        weather_task = tasks.create_task(run_in_threadpool(
            weather_service.fetch_weather, latitude, longitude, growing_environment,
        ))
        # Stage B: Gemini Vision plant identification & visual health assessment.
        image = validated.image
        progress("Identifying plant and analyzing visible health…")
        vision_result = None
        gemini_status = "unavailable"
        if gemini_vision is not None:
            try:
                vision_result = await run_in_threadpool(gemini_vision.analyze, image)
                gemini_status = "available"
            except Exception as error:
                logger.warning("Gemini vision analysis failed (%s).", type(error).__name__)

        plantnet = PlantNetEvidence()
        if validated.quality.quality_status != "poor" and (
            vision_result is None or (vision_result.is_plant_image and vision_result.image_quality != "poor")
        ):
            progress("Cross-checking plant identification…")
            plantnet = await run_in_threadpool(plantnet_service.identify, [image])
        identity = reconcile(vision_result, plantnet)

        routing_vision = vision_result
        if vision_result and (identity.comparison == "disagreement" or validated.quality.quality_status == "poor"):
            routing_vision = vision_result.model_copy(update={"identification_certainty": "uncertain"})
        mobilenet_raw = None
        if should_run_classifier(routing_vision):
            progress("Screening the leaf for disease…")
            try:
                mobilenet_raw = await run_in_threadpool(predictor.predict, image)
            except Exception:
                logger.exception("MobileNet prediction failed.")

        routing = route_analysis(routing_vision, mobilenet_raw)
        if identity.comparison == "disagreement":
            routing.decision.conflict_detected = True
            routing.decision.summary = "Gemini and Pl@ntNet disagree on the species."
            routing.decision.explanation = "Upload a clearer photo of the leaves, flowers or fruit to help confirm identification."

        progress("Evaluating environmental conditions…")
        weather = await weather_task

    progress("Preparing health report…")
    # Stage F: Plant-care profile & 20-section unified health report.
    reliable_identity = (
        vision_result is not None and vision_result.is_plant_image
        and vision_result.identification_certainty in {"moderate", "high"}
        and identity.comparison != "disagreement"
    )
    profile = get_plant_care_profile(
        identity.common_name if reliable_identity else None,
        identity.scientific_name if reliable_identity else None,
    )

    report = build_unified_report(
        vision=vision_result,
        identity=identity,
        root_zone=root_zone,
        gemini_status=gemini_status,
        routing=routing,
        weather=weather,
        profile=profile,
        image_quality=validated.quality,
        growing_environment=growing_environment,
    )

    image_rejected = bool(vision_result is not None and not vision_result.is_plant_image)
    rejection_reason = (
        (vision_result.rejection_reason or "The uploaded image does not appear to show a plant.")
        if image_rejected
        else None
    )

    return AnalyzeResponse(
        success=True,
        image_rejected=image_rejected,
        rejection_reason=rejection_reason,
        image_quality=validated.quality,
        gemini_status=gemini_status,
        hybrid_decision=routing.decision,
        report=report,
        predicted_class=(
            routing.model_prediction.predicted_class
            if routing.model_prediction.applicable
            else None
        ),
        confidence=(
            routing.model_prediction.confidence
            if routing.model_prediction.applicable
            else None
        ),
        top_predictions=(
            routing.model_prediction.top_predictions
            if routing.model_prediction.applicable
            else []
        ),
        comparison=routing.decision.explanation,
    )


@app.post("/chat", response_model=ChatResponse)
async def plant_care_chat(request: Request, payload: ChatRequest):
    chat_limiter.check(request)

    if gemini_chat is None:
        raise HTTPException(
            status_code=503,
            detail="Plant-care chat is currently unavailable.",
        )

    safe_history = [
        {"role": item.role, "content": item.content}
        for item in payload.history[-10:]
    ]

    try:
        answer, model = await run_in_threadpool(
            gemini_chat.reply_with_model,
            payload.message,
            payload.plant_context,
            safe_history,
        )
        return ChatResponse(
            success=True,
            reply=answer,
            model_used=model,
        )
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except Exception as error:
        logger.warning("Gemini chat request failed (%s).", type(error).__name__)
        raise HTTPException(
            status_code=502,
            detail="The plant-care assistant could not respond. Please try again.",
        ) from error


# Keep this mount after all API routes.
app.mount(
    "/",
    StaticFiles(directory=FRONTEND_DIR),
    name="frontend",
)
