"""
pulse_sdk/tracer.py
───────────────────
Provider-agnostic HTTP interceptor for LLM call tracing.
Captures prompt, response, latency, and tokens, then ships
the trace asynchronously to the Pulse ingest API.

Components
----------
TraceBuilder   — builds a valid trace dict from raw HTTP data
AsyncShipper   — POSTs the trace to the ingest API in a background thread
PulseTracer    — public API; wraps any httpx.Client or requests.Session
"""

from __future__ import annotations

import json
import logging
import threading
import time
import uuid
from datetime import datetime, timezone
from typing import Any

logger = logging.getLogger("pulse.sdk")

SDK_VERSION = "1.0.0"


# ──────────────────────────────────────────────────────────────────────────────
# TraceBuilder
# ──────────────────────────────────────────────────────────────────────────────

class TraceBuilder:
    """
    Constructs a trace dict that matches trace.schema.json from raw HTTP data.

    All fields are set here — never by the customer's code.
    Partial data is always preferred over raising an exception.
    """

    def build_llm_call(
        self,
        *,
        customer_id: str,
        session_id: str | None,
        endpoint_url: str,
        request_body: dict,
        response_body: dict | str,
        status_code: int,
        latency_ms: int,
        error: str | None = None,
    ) -> dict:
        """
        Build a complete llm_call trace dict.

        Parameters
        ----------
        customer_id   : Pulse customer identifier set at SDK init time.
        session_id    : Optional conversation grouping key from the customer app.
        endpoint_url  : The URL the request was sent to (records provider agnostically).
        request_body  : Full JSON body sent to the LLM endpoint.
        response_body : Full JSON response from the LLM endpoint, or a raw string
                        if the response could not be parsed.
        status_code   : HTTP status code returned by the endpoint.
        latency_ms    : Round-trip time measured by the SDK interceptor.
        error         : Exception message or None on success.
        """
        # Normalise response_body — store raw string in a wrapper if unparseable
        if isinstance(response_body, str):
            normalised_response = {"raw": response_body}
        else:
            normalised_response = response_body or {}

        tokens = self._extract_tokens(normalised_response)

        return {
            "trace_id":     str(uuid.uuid4()),
            "customer_id":  customer_id,
            "session_id":   session_id,
            "agent_run_id": None,
            "trace_type":   "llm_call",
            "timestamp":    datetime.now(timezone.utc).isoformat(),
            "sdk_version":  SDK_VERSION,
            "llm_call": {
                "endpoint_url":  endpoint_url,
                "request_body":  request_body,
                "response_body": normalised_response,
                "latency_ms":    latency_ms,
                "status_code":   status_code,
                "error":         error,
                "tokens":        tokens,
            },
            "tool_call": None,
        }

    def build_tool_call(
        self,
        *,
        customer_id: str,
        agent_run_id: str,
        step_index: int,
        tool_name: str,
        tool_input: dict,
        tool_output: dict | None,
        latency_ms: int,
        error: str | None = None,
    ) -> dict:
        """
        Build a tool_call trace dict for agentic spans (Phase 2).

        Parameters
        ----------
        agent_run_id  : Groups all spans in one agent execution.
        step_index    : Zero-based position of this tool call in the sequence.
        tool_name     : Name of the function/API the agent called.
        tool_input    : Parameters passed to the tool.
        tool_output   : Result returned by the tool, or None on error.
        latency_ms    : Time from tool call to result.
        error         : Exception message or None on success.
        """
        return {
            "trace_id":     str(uuid.uuid4()),
            "customer_id":  customer_id,
            "session_id":   None,
            "agent_run_id": agent_run_id,
            "trace_type":   "tool_call",
            "timestamp":    datetime.now(timezone.utc).isoformat(),
            "sdk_version":  SDK_VERSION,
            "llm_call":     None,
            "tool_call": {
                "step_index":  step_index,
                "tool_name":   tool_name,
                "tool_input":  tool_input,
                "tool_output": tool_output or {},
                "latency_ms":  latency_ms,
                "error":       error,
            },
        }

    # ── Private helpers ───────────────────────────────────────────────────────

    @staticmethod
    def _extract_tokens(response_body: dict) -> dict:
        """
        Extract token counts from the response body in a provider-agnostic way.

        Tries OpenAI key paths first (prompt_tokens, completion_tokens),
        then Anthropic key paths (input_tokens, output_tokens).
        Falls back to null for any field not present.
        """
        usage = response_body.get("usage", {}) if isinstance(response_body, dict) else {}

        prompt = (
            usage.get("prompt_tokens")   # OpenAI
            or usage.get("input_tokens") # Anthropic
        )
        completion = (
            usage.get("completion_tokens")  # OpenAI
            or usage.get("output_tokens")   # Anthropic
        )
        total = (
            usage.get("total_tokens")                                           # OpenAI
            or ((prompt + completion) if prompt is not None and completion is not None else None)
        )

        return {
            "prompt":     prompt,
            "completion": completion,
            "total":      total,
        }


# ──────────────────────────────────────────────────────────────────────────────
# AsyncShipper
# ──────────────────────────────────────────────────────────────────────────────

class AsyncShipper:
    """
    Delivers a trace dict to the Pulse ingest API in a daemon background thread.

    The customer's application is never blocked by this class.
    All exceptions are caught silently — a failed ship must never surface
    to the caller. Failures are logged at WARNING level to 'pulse.shipper'.
    """

    # How long to wait for the ingest API before giving up (seconds)
    TIMEOUT = 3
    # How long to wait before the single retry (seconds)
    RETRY_DELAY = 0.5

    def __init__(self, ingest_url: str) -> None:
        self.ingest_url = ingest_url

    def ship(self, trace: dict) -> None:
        """
        Serialise trace to JSON and POST to ingest_url in a background thread.
        Returns immediately — caller never waits.
        """
        t = threading.Thread(target=self._send, args=(trace,), daemon=True)
        t.start()

    # ── Private ───────────────────────────────────────────────────────────────

    def _send(self, trace: dict) -> None:
        """Background thread target. Tries once, retries once on connection error."""
        try:
            payload = json.dumps(trace, default=str)
            self._post(payload)
        except Exception as exc:
            # Retry once after a short delay for transient connection errors
            logger.warning("pulse.shipper: first attempt failed (%s), retrying…", exc)
            try:
                time.sleep(self.RETRY_DELAY)
                self._post(json.dumps(trace, default=str))
            except Exception as retry_exc:
                logger.warning(
                    "pulse.shipper: trace dropped after retry. trace_id=%s error=%s",
                    trace.get("trace_id", "unknown"),
                    retry_exc,
                )

    def _post(self, payload: str) -> None:
        """
        Fire a single POST request to the ingest endpoint.
        Uses httpx if available, falls back to urllib (stdlib only).
        Does NOT retry — _send() handles retry logic.
        """
        try:
            import httpx  # preferred: full-featured, supports timeouts cleanly
            with httpx.Client(timeout=self.TIMEOUT) as client:
                resp = client.post(
                    self.ingest_url,
                    content=payload,
                    headers={"Content-Type": "application/json"},
                )
                if resp.status_code >= 400:
                    logger.warning(
                        "pulse.shipper: ingest API returned %s — trace may be invalid.",
                        resp.status_code,
                    )
        except ImportError:
            # Fall back to stdlib urllib — no external dependency required
            import urllib.request
            req = urllib.request.Request(
                self.ingest_url,
                data=payload.encode(),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            urllib.request.urlopen(req, timeout=self.TIMEOUT)


# ──────────────────────────────────────────────────────────────────────────────
# PulseTracer  (public API)
# ──────────────────────────────────────────────────────────────────────────────

class PulseTracer:
    """
    The only class the customer interacts with.

    Usage
    -----
        tracer = PulseTracer(ingest_url="https://ingest.pulse.dev", customer_id="acme")
        client = tracer.wrap(httpx.Client())

        # Use client exactly as before — any provider, any URL
        response = client.post("https://api.openai.com/v1/chat/completions", json={...})
        response = client.post("https://api.anthropic.com/v1/messages", json={...})
        response = client.post("https://my-llama.internal/v1/chat", json={...})

    The wrapped client behaves identically to the original.
    Traces are shipped to Pulse in the background with zero added latency.
    """

    def __init__(
        self,
        ingest_url: str,
        customer_id: str,
        session_id: str | None = None,
    ) -> None:
        """
        Parameters
        ----------
        ingest_url   : URL of the Pulse ingest API (P2's POST /traces endpoint).
        customer_id  : Your Pulse account identifier. Stamped onto every trace.
        session_id   : Optional default session ID. Can be overridden per-request
                       by setting client.pulse_session_id before a call.
        """
        self.ingest_url  = ingest_url
        self.customer_id = customer_id
        self.session_id  = session_id
        self._builder    = TraceBuilder()
        self._shipper    = AsyncShipper(ingest_url)

    # ── httpx support ─────────────────────────────────────────────────────────

    def wrap(self, client: Any) -> Any:
        """
        Wrap an httpx.Client or requests.Session.

        Returns the same object — patched in place — so existing code
        that already holds a reference to the client continues to work.
        """
        client_type = type(client).__name__

        if client_type == "Client":
            # httpx.Client
            return self._wrap_httpx(client)
        elif client_type in ("Session", "HTTPAdapter"):
            # requests.Session
            return self._wrap_requests(client)
        else:
            raise TypeError(
                f"PulseTracer.wrap() expects an httpx.Client or requests.Session, "
                f"got {client_type}. Pass your HTTP client directly."
            )

    def _wrap_httpx(self, client: Any) -> Any:
        """Patch httpx.Client.send() to intercept all outgoing requests."""
        tracer      = self
        original_send = client.send

        def traced_send(request, **kwargs):
            # Decode request body safely
            try:
                req_body = json.loads(request.content.decode()) if request.content else {}
            except Exception:
                req_body = {"raw": request.content.decode(errors="replace") if request.content else ""}

            t0       = time.monotonic()
            error    = None
            response = None

            try:
                response = original_send(request, **kwargs)
            except Exception as exc:
                error      = str(exc)
                latency_ms = int((time.monotonic() - t0) * 1000)
                tracer._capture_and_ship(
                    endpoint_url=str(request.url),
                    request_body=req_body,
                    response_body={},
                    status_code=0,
                    latency_ms=latency_ms,
                    error=error,
                    session_id=getattr(client, "pulse_session_id", tracer.session_id),
                )
                raise  # re-raise so the customer's error handling still works

            latency_ms = int((time.monotonic() - t0) * 1000)

            # Decode response body safely
            try:
                resp_body = response.json()
            except Exception:
                resp_body = response.text

            tracer._capture_and_ship(
                endpoint_url=str(request.url),
                request_body=req_body,
                response_body=resp_body,
                status_code=response.status_code,
                latency_ms=latency_ms,
                error=None,
                session_id=getattr(client, "pulse_session_id", tracer.session_id),
            )

            return response

        client.send = traced_send
        return client

    def _wrap_requests(self, session: Any) -> Any:
        """Patch requests.Session.request() to intercept all outgoing requests."""
        tracer           = self
        original_request = session.request

        def traced_request(method, url, **kwargs):
            req_body = kwargs.get("json") or kwargs.get("data") or {}
            if isinstance(req_body, (bytes, str)):
                try:
                    req_body = json.loads(req_body)
                except Exception:
                    req_body = {"raw": str(req_body)}

            t0       = time.monotonic()
            error    = None
            response = None

            try:
                response = original_request(method, url, **kwargs)
            except Exception as exc:
                error      = str(exc)
                latency_ms = int((time.monotonic() - t0) * 1000)
                tracer._capture_and_ship(
                    endpoint_url=url,
                    request_body=req_body,
                    response_body={},
                    status_code=0,
                    latency_ms=latency_ms,
                    error=error,
                    session_id=getattr(session, "pulse_session_id", tracer.session_id),
                )
                raise

            latency_ms = int((time.monotonic() - t0) * 1000)

            try:
                resp_body = response.json()
            except Exception:
                resp_body = response.text

            tracer._capture_and_ship(
                endpoint_url=url,
                request_body=req_body,
                response_body=resp_body,
                status_code=response.status_code,
                latency_ms=latency_ms,
                error=None,
                session_id=getattr(session, "pulse_session_id", tracer.session_id),
            )

            return response

        session.request = traced_request
        return session

    # ── Agentic support (Phase 2 stub) ────────────────────────────────────────

    def wrap_tool(self, fn: Any, *, agent_run_id: str, step_index: int) -> Any:
        """
        Wrap a Python callable used as an agent tool (Phase 2).

        Captures the tool's inputs, outputs, latency, and any error,
        then ships a tool_call trace. Returns a wrapped version of fn.

        Example
        -------
            check_order = tracer.wrap_tool(
                check_order_status,
                agent_run_id="run-00088",
                step_index=0,
            )
            result = check_order(order_id="ORD-9821")
        """
        tracer = self

        def traced_tool(*args, **kwargs):
            tool_input = {"args": list(args), "kwargs": kwargs}
            t0         = time.monotonic()
            error      = None
            output     = None

            try:
                output = fn(*args, **kwargs)
            except Exception as exc:
                error = str(exc)
                latency_ms = int((time.monotonic() - t0) * 1000)
                trace = tracer._builder.build_tool_call(
                    customer_id=tracer.customer_id,
                    agent_run_id=agent_run_id,
                    step_index=step_index,
                    tool_name=fn.__name__,
                    tool_input=tool_input,
                    tool_output={},
                    latency_ms=latency_ms,
                    error=error,
                )
                tracer._shipper.ship(trace)
                raise

            latency_ms = int((time.monotonic() - t0) * 1000)
            tool_output = output if isinstance(output, dict) else {"result": output}
            trace = tracer._builder.build_tool_call(
                customer_id=tracer.customer_id,
                agent_run_id=agent_run_id,
                step_index=step_index,
                tool_name=fn.__name__,
                tool_input=tool_input,
                tool_output=tool_output,
                latency_ms=latency_ms,
                error=None,
            )
            tracer._shipper.ship(trace)
            return output

        traced_tool.__name__ = fn.__name__
        traced_tool.__doc__  = fn.__doc__
        return traced_tool

    # ── Internal ──────────────────────────────────────────────────────────────

    def _capture_and_ship(
        self,
        *,
        endpoint_url: str,
        request_body: dict,
        response_body: Any,
        status_code: int,
        latency_ms: int,
        error: str | None,
        session_id: str | None,
    ) -> None:
        """Build a trace and ship it. All exceptions caught silently."""
        try:
            trace = self._builder.build_llm_call(
                customer_id=self.customer_id,
                session_id=session_id,
                endpoint_url=endpoint_url,
                request_body=request_body,
                response_body=response_body,
                status_code=status_code,
                latency_ms=latency_ms,
                error=error,
            )
            self._shipper.ship(trace)
        except Exception as exc:
            logger.warning("pulse.sdk: failed to build/ship trace: %s", exc)