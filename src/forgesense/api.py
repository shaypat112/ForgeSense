"""Loopback HTTP adapter for saved ForgeSense profiles."""

import asyncio
import json
import re
from collections.abc import Iterable
from dataclasses import asdict
from math import isfinite
from pathlib import Path
from time import perf_counter

from fastapi import FastAPI, HTTPException, Request
from python_multipart.exceptions import MultipartParseError
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile
from starlette.middleware.cors import CORSMiddleware
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.requests import ClientDisconnect

from forgesense.artifacts import SCHEMA_VERSION, Profile, load_profile
from forgesense.audio import MAX_WAV_BYTES, AudioError
from forgesense.inspection import inspect_wav

MAX_REQUEST_BYTES = MAX_WAV_BYTES + 16_384
MODEL_VERSION = str(SCHEMA_VERSION)
MAX_RUN_SUMMARY_BYTES = 64 * 1024
IDENTIFIER = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}")
COUNT_FIELDS = frozenset(
    {
        "true_negative",
        "false_positive",
        "false_negative",
        "true_positive",
        "normal_abstained",
        "anomaly_abstained",
        "total",
        "scored",
        "scored_anomalies",
        "scored_normals",
    }
)
RATE_FIELDS = frozenset(
    {
        "coverage",
        "selective_error",
        "normal_abstention_rate",
        "anomaly_abstention_rate",
        "conservative_missed_anomaly_rate",
        "decided_fpr",
        "decided_recall",
        "auroc",
        "average_precision",
        "standardized_partial_auroc_fpr_0_10",
    }
)
LATENCY_FIELDS = frozenset({"latency_p50_ms", "latency_p95_ms"})


def _public_metrics(group: object) -> dict:
    if (
        not isinstance(group, dict)
        or not (COUNT_FIELDS | RATE_FIELDS | LATENCY_FIELDS) <= group.keys()
    ):
        raise ValueError("Run summary metrics are incomplete")
    metrics = {
        key: group[key] for key in sorted(COUNT_FIELDS | RATE_FIELDS | LATENCY_FIELDS)
    }
    for key, value in metrics.items():
        if key in COUNT_FIELDS:
            valid = type(value) is int and value >= 0
        elif value is None:
            valid = key in RATE_FIELDS
        else:
            valid = (
                type(value) in (float, int)
                and 0 <= value <= (1 if key in RATE_FIELDS else 1e308)
                and isfinite(value)
            )
        if not valid:
            raise ValueError(f"Invalid run summary metric: {key}")
    return metrics


def _load_run_summary(path: Path) -> dict:
    with path.open("rb") as stream:
        payload = stream.read(MAX_RUN_SUMMARY_BYTES + 1)
    if len(payload) > MAX_RUN_SUMMARY_BYTES:
        raise ValueError("Run summary exceeds the byte limit")
    summary = json.loads(payload)
    if not isinstance(summary, dict) or summary.get("dataset_kind") not in (
        "fixture",
        "benchmark",
    ):
        raise ValueError("Invalid run summary dataset kind")
    machine = summary.get("machine_type")
    domains = summary.get("by_domain")
    if not isinstance(machine, str) or not IDENTIFIER.fullmatch(machine):
        raise ValueError("Invalid run summary machine type")
    if (
        not isinstance(domains, dict)
        or not domains
        or domains.keys() - {"source", "target"}
    ):
        raise ValueError("Invalid run summary domains")
    return {
        "dataset_kind": summary["dataset_kind"],
        "machine_type": machine,
        "overall": _public_metrics(summary.get("overall")),
        "by_domain": {
            name: _public_metrics(metrics) for name, metrics in domains.items()
        },
    }


async def _read_upload(request: Request) -> tuple[str, bytes]:
    media_type = (
        request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
    )
    if media_type != "multipart/form-data":
        raise HTTPException(422, "Expected multipart form data")
    length = request.headers.get("content-length")
    if length is not None:
        if not length.isascii() or not length.isdecimal() or len(length) > 20:
            raise HTTPException(400, "Invalid Content-Length")
        if int(length) > MAX_REQUEST_BYTES:
            raise HTTPException(413, "Upload is too large")

    body = bytearray()
    try:
        async with asyncio.timeout(15):
            async for chunk in request.stream():
                if len(body) + len(chunk) > MAX_REQUEST_BYTES:
                    raise HTTPException(413, "Upload is too large")
                body.extend(chunk)
    except TimeoutError as exc:
        raise HTTPException(408, "Upload timed out") from exc
    except ClientDisconnect as exc:
        raise HTTPException(400, "Upload was interrupted") from exc

    async def receive():
        return {"type": "http.request", "body": bytes(body), "more_body": False}

    bounded_request = Request(request.scope, receive)
    try:
        async with bounded_request.form(
            max_files=1, max_fields=1, max_part_size=1024
        ) as form:
            profile_id = form.get("profile_id")
            upload = form.get("wav")
            if not isinstance(profile_id, str) or not IDENTIFIER.fullmatch(profile_id):
                raise HTTPException(400, "Invalid profile identifier")
            if not isinstance(upload, UploadFile):
                raise HTTPException(422, "Expected a WAV upload")
            if upload.size is not None and upload.size > MAX_WAV_BYTES:
                raise HTTPException(413, "Upload is too large")
            wav = await upload.read(MAX_WAV_BYTES + 1)
            if len(wav) > MAX_WAV_BYTES:
                raise HTTPException(413, "Upload is too large")
            return profile_id, wav
    except MultipartParseError as exc:
        raise HTTPException(422, "Malformed multipart upload") from exc


def create_app(
    profile_paths: Iterable[Path] = (), run_summaries: Iterable[str] = ()
) -> FastAPI:
    """Load explicitly configured profiles and summaries before serving."""
    profiles: dict[str, Profile] = {}
    for path in profile_paths:
        profile = load_profile(path)
        profile_id = profile.metadata.profile_id
        if profile_id in profiles:
            raise ValueError(f"Duplicate profile ID: {profile_id}")
        profiles[profile_id] = profile
    summaries = {}
    for entry in run_summaries:
        run_id, _, path = entry.partition("=")
        if not path or not IDENTIFIER.fullmatch(run_id) or run_id in summaries:
            raise ValueError("Expected a unique RUN_ID=PATH for each run summary")
        summaries[run_id] = _load_run_summary(Path(path))

    app = FastAPI(
        title="ForgeSense", version=MODEL_VERSION, docs_url=None, redoc_url=None
    )
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
        allow_methods=["GET", "POST"],
    )
    inspection_slot = asyncio.Lock()

    @app.get("/health")
    async def health():
        return {"status": "ok", "version": MODEL_VERSION}

    @app.get("/v1/profiles")
    async def list_profiles():
        return [
            {
                "profile_id": profile.metadata.profile_id,
                "machine_type": profile.metadata.machine_type,
                "model_version": MODEL_VERSION,
                "enrollment_count": profile.metadata.calibration_count,
                "ready": True,
            }
            for profile in profiles.values()
        ]

    @app.get("/v1/runs/{run_id}/summary")
    async def run_summary(run_id: str):
        if not IDENTIFIER.fullmatch(run_id):
            raise HTTPException(400, "Invalid run identifier")
        if run_id not in summaries:
            raise HTTPException(404, "Unknown run")
        return {"run_id": run_id, **summaries[run_id]}

    @app.post("/v1/inspect")
    async def inspect(request: Request):
        if not profiles:
            raise HTTPException(503, "No inspection profiles are loaded")
        if inspection_slot.locked():
            raise HTTPException(503, "Inspection is busy")
        async with inspection_slot:
            profile_id, wav = await _read_upload(request)
            profile = profiles.get(profile_id)
            if profile is None:
                raise HTTPException(404, "Unknown profile")
            start = perf_counter()
            try:
                result = await run_in_threadpool(inspect_wav, wav, profile)
            except AudioError as exc:
                raise HTTPException(422, "Malformed or unsupported WAV") from exc
            except ValueError as exc:
                raise HTTPException(503, "Profile could not score the WAV") from exc
        return {
            **asdict(result),
            "profile_id": profile_id,
            "model_version": MODEL_VERSION,
            "enrollment_count": profile.metadata.calibration_count,
            "latency_ms": (perf_counter() - start) * 1000,
        }

    return app
