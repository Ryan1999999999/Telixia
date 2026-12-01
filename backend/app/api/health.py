"""Health check: is the API up, and are its dependencies reachable?"""

from __future__ import annotations

import os

import httpx
from fastapi import APIRouter

from telixia.services.rag_engine import RagEngine

from ..core.config import API_VERSION, get_api_settings
from ..core.database import db_is_up
from ..schemas.chat import HealthCheckResponse

router = APIRouter(tags=["health"])


async def qdrant_is_up() -> bool:
    s = get_api_settings().rag
    try:
        async with httpx.AsyncClient(timeout=3) as client:            # async HTTP: never blocks the loop
            r = await client.get(f"{s.qdrant_url}/collections",
                                 headers={"api-key": s.qdrant_api_key.get_secret_value()})
        return r.status_code == 200
    except httpx.HTTPError:
        return False


def llm_configured() -> bool:
    from telixia.generation import llm

    provider = os.getenv("LLM_PROVIDER", "mistral").lower()
    key_name = "MISTRAL_API_KEY" if provider == "mistral" else \
        getattr(llm, "OPENAI_COMPATIBLE", {}).get(provider, ("", ""))[0]
    return bool(key_name and os.getenv(key_name))


@router.get("/health", response_model=HealthCheckResponse, summary="API and dependencies status")
async def health() -> HealthCheckResponse:
    services = {
        "postgres": await db_is_up(),
        "qdrant": await qdrant_is_up(),
        "llm_configured": llm_configured(),
        "models_loaded": RagEngine.loaded(),
    }
    return HealthCheckResponse(status="healthy" if all(services.values()) else "degraded",
                               version=API_VERSION, services=services)