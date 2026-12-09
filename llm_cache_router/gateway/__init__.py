from __future__ import annotations

from typing import TYPE_CHECKING, Any

from llm_cache_router.gateway.config import GatewayConfig, build_router_from_env

if TYPE_CHECKING:
    from llm_cache_router.gateway.app import create_app as create_app

__all__ = ["create_app", "GatewayConfig", "build_router_from_env"]


def __getattr__(name: str) -> Any:
    if name == "create_app":
        try:
            from llm_cache_router.gateway.app import create_app
        except ImportError as exc:
            raise ImportError(
                "FastAPI gateway dependencies are required for `create_app`. "
                "Install with: pip install 'llm-cache-router[fastapi]'"
            ) from exc
        return create_app
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
