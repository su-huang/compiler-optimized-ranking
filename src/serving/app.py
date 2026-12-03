"""Same-origin Ranking Lab and instrumented, bounded model serving."""

import asyncio
import hmac
import logging
import os
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, Response, Depends
from fastapi.staticfiles import StaticFiles
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)
from pydantic import BaseModel, Field, StrictStr, field_validator
from src.serving.batching import AdaptiveBatcher, QueueFullError
from src.serving.canary import CanaryRouter

MODEL_DIR = os.getenv("MODEL_DIR", "checkpoints/distilbert-ranker-50k-1ep")
COMPILE_MODEL = os.getenv("COMPILE_MODEL", "false").lower() == "true"
REQUEST_TIMEOUT = float(os.getenv("REQUEST_TIMEOUT", "20"))
REQUEST_COUNT = Counter("predict_requests_total", "Successful requests", ["served_by"])
ERROR_COUNT = Counter("predict_errors_total", "Failed attempts")
LATENCY_HISTOGRAM = Histogram("predict_latency_seconds", "Prediction handler duration")
QUEUE_DEPTH_GAUGE = Gauge("batcher_queue_depth", "Waiting requests", ["batcher"])
model_state = {}
inference_lock = threading.Lock()


def _load_model(directory, device, compile_model=False):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    if not Path(directory, "config.json").is_file():
        raise RuntimeError(f"Missing local checkpoint: {directory}; see README.md")
    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
    model = (
        AutoModelForSequenceClassification.from_pretrained(
            directory, local_files_only=True
        )
        .to(device)
        .eval()
    )
    if model.config.num_labels != 2:
        raise RuntimeError("Ranking Lab requires a two-class pairwise checkpoint")
    if compile_model:
        model = torch.compile(model, dynamic=True)
    return model, tokenizer


def _sync(device):
    import torch

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def _predict_batch(pairs, model, tokenizer, device):
    import torch

    # Lock wait is deliberately separate from queue and model execution.
    waiting = time.perf_counter()
    with inference_lock, torch.inference_mode():
        acquired = time.perf_counter()
        inputs = tokenizer(
            [p[0] for p in pairs],
            [p[1] for p in pairs],
            truncation=True,
            max_length=256,
            padding=True,
            return_tensors="pt",
            # The checkpoint's saved tokenizer is BertTokenizer, which emits
            # token_type_ids; DistilBERT has no segment embeddings. transformers 5.x
            # silently ignores them, but the pinned 4.x rejects them in forward().
            return_token_type_ids=False,
        )
        tokenized = time.perf_counter()
        inputs = inputs.to(device)
        _sync(device)
        execution = time.perf_counter()
        probs = torch.softmax(model(**inputs).logits, dim=-1)
        _sync(device)
        executed = time.perf_counter()
        rows = probs.cpu().tolist()
    timing = {
        "lock_wait_ms": (acquired - waiting) * 1000,
        "tokenization_ms": (tokenized - acquired) * 1000,
        "transfer_ms": (execution - tokenized) * 1000,
        "model_ms": (executed - execution) * 1000,
    }
    return [
        (
            {
                "preferred": "text_a" if row[1] > row[0] else "text_b",
                "confidence": max(row),
                "timing": timing,
            }
        )
        for row in rows
    ]


async def _start_variant(variant, directory, device):
    model, tokenizer = await asyncio.to_thread(
        _load_model, directory, device, COMPILE_MODEL and variant == "stable"
    )
    fn = lambda pairs, m=model, t=tokenizer: _predict_batch(pairs, m, t, device)
    # Always warm real models, including eager execution, before readiness.
    for size in (1, 4):
        await asyncio.to_thread(fn, [("warmup a", "warmup b")] * size)
    batcher = AdaptiveBatcher(fn)
    batcher.start()
    return batcher


@asynccontextmanager
async def lifespan(app):
    batchers = []
    try:
        import torch

        device = torch.device(
            "cuda"
            if torch.cuda.is_available()
            else "mps" if torch.backends.mps.is_available() else "cpu"
        )
        stable = await _start_variant("stable", MODEL_DIR, device)
        batchers.append(stable)
        model_state["stable_batcher"] = stable
        router = CanaryRouter(
            canary_traffic_fraction=float(os.getenv("CANARY_TRAFFIC_FRACTION", ".05"))
        )
        # A broken canary must never take stable down with it: serve stable-only.
        try:
            canary = await _start_variant(
                "canary", os.getenv("CANARY_MODEL_DIR", MODEL_DIR), device
            )
            batchers.append(canary)
            model_state["canary_batcher"] = canary
        except Exception:
            logging.exception("Canary startup failed; serving stable only")
            router.available = False
        model_state["canary_router"] = router
        model_state["ready"] = True
    except Exception:
        logging.exception(
            "Model startup failed; interface remains available, predictions disabled"
        )
        for batcher in batchers:
            await batcher.stop()
        batchers = []
    try:
        yield
    finally:
        model_state["ready"] = False
        await asyncio.gather(*(b.stop() for b in batchers))
        model_state.clear()


app = FastAPI(lifespan=lifespan)


class PredictRequest(BaseModel):
    text_a: StrictStr = Field(min_length=1, max_length=2000)
    text_b: StrictStr = Field(min_length=1, max_length=2000)

    @field_validator("text_a", "text_b")
    @classmethod
    def not_blank(cls, value):
        if not value.strip():
            raise ValueError("Enter a review, not only whitespace")
        return value.strip()


class PredictResponse(BaseModel):
    preferred: str
    confidence: float
    served_by: str
    route: str
    timing: dict


# Single-process global admission budget: bounded memory, independent of spoofed
# forwarding headers. Edge per-client limits are additionally required in production.
_tokens = 30.0
_updated = time.monotonic()


@app.middleware("http")
async def bounds(request: Request, call_next):
    global _tokens, _updated
    if request.url.path == "/predict":
        now = time.monotonic()
        _tokens = min(30, _tokens + (now - _updated) * 0.5)
        _updated = now
        if _tokens < 1:
            return Response(
                "Demo busy; try again shortly.",
                status_code=429,
                headers={"Retry-After": "5"},
            )
        _tokens -= 1
        # Enforce actual streamed body size, not just Content-Length.
        body = bytearray()

        async def read_body():
            async for chunk in request.stream():
                body.extend(chunk)
                if len(body) > 32768:
                    raise ValueError("Body too large")

        try:
            await asyncio.wait_for(read_body(), 5)
        except ValueError:
            return Response("Request body exceeds 32 KiB.", status_code=413)
        except asyncio.TimeoutError:
            return Response("Request body timed out.", status_code=408)
        request._body = bytes(body)
    return await call_next(request)


@app.get("/health")
def health():
    return {"status": "ok" if model_state.get("ready") else "unavailable"}


def admin(request: Request):
    token = os.getenv("ADMIN_TOKEN", "")
    if not token or not hmac.compare_digest(
        request.headers.get("authorization", ""), "Bearer " + token
    ):
        raise HTTPException(404)


@app.get("/metrics", dependencies=[Depends(admin)])
def metrics():
    for name in ("stable", "canary"):
        if name + "_batcher" in model_state:
            QUEUE_DEPTH_GAUGE.labels(batcher=name).set(
                model_state[name + "_batcher"].queue_depth
            )
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/canary/status", dependencies=[Depends(admin)])
def canary_status():
    if not model_state.get("ready"):
        raise HTTPException(503, "Model unavailable")
    return model_state["canary_router"].status()


@app.post("/canary/reset", dependencies=[Depends(admin)])
def canary_reset():
    if not model_state.get("ready"):
        raise HTTPException(503, "Model unavailable")
    model_state["canary_router"].reset()
    return model_state["canary_router"].status()


async def _serve(payload):
    router = model_state["canary_router"]
    canary = router.should_route_to_canary()
    route = "canary" if canary else "stable"
    if canary:
        start = time.perf_counter()
        try:
            result, metadata = await model_state["canary_batcher"].submit(
                (payload.text_a, payload.text_b), with_metadata=True
            )
            router.record_canary_result(True, (time.perf_counter() - start) * 1000)
            return result, metadata, "canary", route
        except Exception:
            router.record_canary_result(False, (time.perf_counter() - start) * 1000)
            ERROR_COUNT.inc()
            route = "canary → stable fallback"
    result, metadata = await model_state["stable_batcher"].submit(
        (payload.text_a, payload.text_b), with_metadata=True
    )
    return result, metadata, "stable", route


@app.post("/predict", response_model=PredictResponse)
async def predict(payload: PredictRequest, request: Request):
    if not model_state.get("ready"):
        raise HTTPException(
            503, "Model unavailable or still starting. Please try later."
        )
    start = time.perf_counter()
    work = asyncio.create_task(_serve(payload))

    async def disconnected():
        while not await request.is_disconnected():
            await asyncio.sleep(0.1)

    watcher = asyncio.create_task(disconnected())
    try:
        done, _ = await asyncio.wait(
            [work, watcher],
            timeout=REQUEST_TIMEOUT,
            return_when=asyncio.FIRST_COMPLETED,
        )
        if watcher in done:
            raise HTTPException(499, "Client disconnected")
        if work not in done:
            raise HTTPException(504, "Prediction timed out; please try later.")
        result, metadata, variant, route = work.result()
        elapsed = (time.perf_counter() - start) * 1000
        REQUEST_COUNT.labels(served_by=variant).inc()
        LATENCY_HISTOGRAM.observe(elapsed / 1000)
        return PredictResponse(
            preferred=result["preferred"],
            confidence=result["confidence"],
            served_by=variant,
            route=route,
            timing={**result["timing"], **metadata, "server_ms": elapsed},
        )
    except QueueFullError:
        raise HTTPException(503, "Prediction queue full; please try later.")
    except HTTPException:
        raise
    except Exception:
        ERROR_COUNT.inc()
        raise HTTPException(503, "Inference unavailable; please try later.")
    finally:
        work.cancel()
        watcher.cancel()
        await asyncio.gather(work, watcher, return_exceptions=True)


app.mount(
    "/",
    StaticFiles(
        directory=Path(__file__).resolve().parents[2] / "web" / "public", html=True
    ),
    name="demo",
)
