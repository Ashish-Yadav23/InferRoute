from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[1])

_BLOCK_FASTAPI_HEADER = """
import sys
class _BlockOptionalGatewayDeps:
    def find_spec(self, fullname, path=None, target=None):
        top = fullname.split(".")[0]
        if top in {"fastapi", "starlette", "uvicorn"}:
            raise ModuleNotFoundError(f"No module named '{top}'")
        return None
sys.meta_path.insert(0, _BlockOptionalGatewayDeps())
"""


def _run_without_fastapi(snippet: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", _BLOCK_FASTAPI_HEADER + "\n" + snippet],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )


def test_import_package_and_gateway_config_without_fastapi() -> None:
    proc = _run_without_fastapi(
        """
import sys
import llm_cache_router
from llm_cache_router.gateway import GatewayConfig, build_router_from_env
from llm_cache_router.gateway.config import GatewayConfig as DirectGatewayConfig

assert llm_cache_router.LLMRouter is not None
assert llm_cache_router.GatewayConfig is GatewayConfig
assert GatewayConfig is DirectGatewayConfig
assert llm_cache_router.create_app is None
assert "fastapi" not in sys.modules
assert "llm_cache_router.gateway.app" not in sys.modules
cfg = GatewayConfig.from_env({"OPENAI_API_KEY": "sk-test-1234", "OPENAI_MODELS": "gpt-4o-mini"})
assert cfg.providers["openai"]["models"] == ["gpt-4o-mini"]
assert build_router_from_env({"OPENAI_API_KEY": "sk-test-1234", "EMBEDDING_MODEL": "hash"}) is not None
"""
    )
    assert proc.returncode == 0, proc.stderr


def test_non_gateway_cli_commands_succeed_without_fastapi() -> None:
    proc = _run_without_fastapi(
        """
import contextlib, io, json, sys
from llm_cache_router import cli

sys.argv = ["llm-cache-router", "demo"]
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    cli.main()
payload = json.loads(buf.getvalue())
assert payload["cache_hits"] == 1
assert payload["total_requests"] == 2
assert "fastapi" not in sys.modules
"""
    )
    assert proc.returncode == 0, proc.stderr


def test_serve_and_create_app_fail_clearly_without_fastapi() -> None:
    serve_proc = _run_without_fastapi(
        """
import sys
from llm_cache_router import cli

sys.argv = ["llm-cache-router", "serve"]
try:
    cli.main()
except SystemExit as exc:
    msg = str(exc)
    assert "llm-cache-router[fastapi]" in msg, msg
    assert "FastAPI" in msg, msg
    sys.exit(0)
raise AssertionError("Expected SystemExit when running serve without FastAPI")
"""
    )
    assert serve_proc.returncode == 0, serve_proc.stderr

    create_app_proc = _run_without_fastapi(
        """
import sys
import llm_cache_router.gateway as gw

try:
    _ = gw.create_app
except ImportError as exc:
    assert "llm-cache-router[fastapi]" in str(exc)
    sys.exit(0)
raise AssertionError("Expected ImportError when accessing gateway.create_app without FastAPI")
"""
    )
    assert create_app_proc.returncode == 0, create_app_proc.stderr


def test_create_app_works_when_fastapi_is_installed() -> None:
    from llm_cache_router import GatewayConfig as RootGatewayConfig
    from llm_cache_router import create_app as root_create_app
    from llm_cache_router.gateway import GatewayConfig, create_app
    from llm_cache_router.models import CacheConfig

    assert RootGatewayConfig is GatewayConfig
    assert root_create_app is create_app
    assert callable(create_app)

    app = create_app(
        GatewayConfig(providers={}, cache=CacheConfig(embedding_model="hash")),
        enable_metrics=False,
    )
    routes = {getattr(route, "path", None) for route in app.routes}
    assert "/health" in routes
    assert "/v1/models" in routes
    assert "/v1/chat/completions" in routes
    assert isinstance(json.loads(GatewayConfig().model_dump_json()), dict)
