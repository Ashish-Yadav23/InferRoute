"""Run with the wheel environment's `python -I tests/smoke_distribution.py`.

No pytest, source-tree imports, optional services, or ML stack are needed.
"""

from __future__ import annotations

import contextlib
import io
import json
import socket
import sys
import threading
from collections.abc import Callable
from importlib.metadata import distribution
from importlib.resources import files
from pathlib import Path
from typing import Any


def _is_loopback_address(address: object) -> bool:
    return isinstance(address, tuple) and len(address) >= 2 and address[0] in ("127.0.0.1", "::1")


def no_network(*args: object, **kwargs: object) -> None:
    raise AssertionError("The installed-package demo must not access the network")


_original_connect = socket.socket.connect
_self_pipe_scope = threading.local()


def _blocked_connect(sock: socket.socket, address: object) -> None:
    if getattr(_self_pipe_scope, "active", False) and _is_loopback_address(address):
        _original_connect(sock, address)
        return
    raise AssertionError("The installed-package demo must not access the network")


def _wrap_make_self_pipe(original: Callable[[Any], None]) -> Callable[[Any], None]:
    def _wrapped(loop: Any) -> None:
        prev = getattr(_self_pipe_scope, "active", False)
        _self_pipe_scope.active = True
        try:
            original(loop)
        finally:
            _self_pipe_scope.active = prev

    return _wrapped


socket.socket.connect = _blocked_connect  # type: ignore[method-assign]
socket.socket.connect_ex = no_network  # type: ignore[method-assign]
socket.getaddrinfo = no_network  # type: ignore[assignment]

if sys.platform == "win32":
    import asyncio.proactor_events
    import asyncio.selector_events

    asyncio.proactor_events.BaseProactorEventLoop._make_self_pipe = _wrap_make_self_pipe(  # type: ignore[method-assign]
        asyncio.proactor_events.BaseProactorEventLoop._make_self_pipe
    )
    asyncio.selector_events.BaseSelectorEventLoop._make_self_pipe = _wrap_make_self_pipe(  # type: ignore[method-assign]
        asyncio.selector_events.BaseSelectorEventLoop._make_self_pipe
    )


def _assert_blocked(fn: Callable[[], object]) -> None:
    try:
        fn()
    except AssertionError:
        return
    raise AssertionError("Expected network operation to remain blocked")


test_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
try:
    _assert_blocked(lambda: test_sock.connect(("93.184.216.34", 443)))
    _assert_blocked(lambda: test_sock.connect(("127.0.0.1", 6379)))
    _assert_blocked(lambda: test_sock.connect_ex(("127.0.0.1", 6379)))
    _assert_blocked(lambda: socket.getaddrinfo("example.com", 443))
    _assert_blocked(lambda: socket.getaddrinfo("localhost", 6379))
finally:
    test_sock.close()

import llm_cache_router  # noqa: E402
from llm_cache_router.pricing.manager import get_pricing_manager  # noqa: E402

assert Path(llm_cache_router.__file__).resolve().is_relative_to(Path(sys.prefix).resolve()), (
    "Smoke test must import the installed wheel, not the source checkout"
)
package = files("llm_cache_router")
assert package.joinpath("py.typed").is_file()
assert package.joinpath("demo.py").is_file()
pricing = json.loads(package.joinpath("pricing/pricing.json").read_text(encoding="utf-8"))
assert "openai/gpt-4o-mini" in pricing
assert get_pricing_manager().get("openai/gpt-4o-mini") == pricing["openai/gpt-4o-mini"]


# Fail even if pricing refresh would swallow a blocked connection error.
async def no_pricing() -> None:
    raise AssertionError("The installed-package demo must not refresh pricing")


get_pricing_manager().ensure_fresh = no_pricing  # type: ignore[method-assign]
entrypoint = next(
    entry
    for entry in distribution("llm-cache-router").entry_points
    if entry.group == "console_scripts" and entry.name == "llm-cache-router"
)
sys.argv = ["llm-cache-router", "demo"]
output = io.StringIO()
with contextlib.redirect_stdout(output):
    entrypoint.load()()
result = json.loads(output.getvalue())
assert result["first_cache_hit"] is False
assert result["second_cache_hit"] is True
assert result["provider_calls"] == 1
assert result["total_requests"] == 2
assert result["cache_hits"] == 1
assert result["total_cost_usd"] == 0.0
assert "fixed demo response" in result["response"]
print(output.getvalue(), end="")
print("Installed-wheel CLI, offline demo, pricing.json, and py.typed smoke checks passed.")
