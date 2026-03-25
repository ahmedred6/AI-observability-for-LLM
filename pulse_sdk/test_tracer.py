"""
pulse_sdk/test_tracer.py
────────────────────────
Unit tests for TraceBuilder, AsyncShipper, and PulseTracer.

Run with:  python -m pytest pulse_sdk/test_tracer.py -v
"""

import json
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from unittest.mock import MagicMock, patch

from tracer import AsyncShipper, PulseTracer, TraceBuilder, SDK_VERSION


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

def make_openai_response(content="Hello", prompt_tokens=10, completion_tokens=5):
    return {
        "choices": [{"message": {"role": "assistant", "content": content}}],
        "usage": {
            "prompt_tokens":     prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens":      prompt_tokens + completion_tokens,
        },
    }

def make_anthropic_response(content="Hi"):
    return {
        "content": [{"type": "text", "text": content}],
        "usage": {"input_tokens": 8, "output_tokens": 4},
    }


# ──────────────────────────────────────────────────────────────────────────────
# TraceBuilder tests
# ──────────────────────────────────────────────────────────────────────────────

class TestTraceBuilder(unittest.TestCase):

    def setUp(self):
        self.builder = TraceBuilder()

    # ── Envelope fields ───────────────────────────────────────────────────────

    def test_required_envelope_fields_present(self):
        trace = self.builder.build_llm_call(
            customer_id="acme",
            session_id=None,
            endpoint_url="https://api.openai.com/v1/chat/completions",
            request_body={"messages": [{"role": "user", "content": "Hi"}]},
            response_body=make_openai_response(),
            status_code=200,
            latency_ms=500,
        )
        for field in ["trace_id", "customer_id", "session_id", "agent_run_id",
                      "trace_type", "timestamp", "sdk_version", "llm_call", "tool_call"]:
            self.assertIn(field, trace, f"Missing field: {field}")

    def test_trace_type_is_llm_call(self):
        trace = self.builder.build_llm_call(
            customer_id="x", session_id=None,
            endpoint_url="https://example.com",
            request_body={}, response_body={},
            status_code=200, latency_ms=100,
        )
        self.assertEqual(trace["trace_type"], "llm_call")

    def test_agent_run_id_is_none_for_llm_call(self):
        trace = self.builder.build_llm_call(
            customer_id="x", session_id=None,
            endpoint_url="https://example.com",
            request_body={}, response_body={},
            status_code=200, latency_ms=100,
        )
        self.assertIsNone(trace["agent_run_id"])

    def test_tool_call_field_is_none_for_llm_call(self):
        trace = self.builder.build_llm_call(
            customer_id="x", session_id=None,
            endpoint_url="https://example.com",
            request_body={}, response_body={},
            status_code=200, latency_ms=100,
        )
        self.assertIsNone(trace["tool_call"])

    def test_sdk_version_stamped(self):
        trace = self.builder.build_llm_call(
            customer_id="x", session_id=None,
            endpoint_url="https://example.com",
            request_body={}, response_body={},
            status_code=200, latency_ms=100,
        )
        self.assertEqual(trace["sdk_version"], SDK_VERSION)

    def test_unique_trace_ids(self):
        traces = [
            self.builder.build_llm_call(
                customer_id="x", session_id=None,
                endpoint_url="https://example.com",
                request_body={}, response_body={},
                status_code=200, latency_ms=i,
            )
            for i in range(10)
        ]
        ids = [t["trace_id"] for t in traces]
        self.assertEqual(len(set(ids)), 10)

    # ── Token extraction ──────────────────────────────────────────────────────

    def test_openai_tokens_extracted(self):
        trace = self.builder.build_llm_call(
            customer_id="x", session_id=None,
            endpoint_url="https://api.openai.com/v1/chat/completions",
            request_body={}, response_body=make_openai_response(prompt_tokens=42, completion_tokens=18),
            status_code=200, latency_ms=100,
        )
        tokens = trace["llm_call"]["tokens"]
        self.assertEqual(tokens["prompt"],     42)
        self.assertEqual(tokens["completion"], 18)
        self.assertEqual(tokens["total"],      60)

    def test_anthropic_tokens_extracted(self):
        trace = self.builder.build_llm_call(
            customer_id="x", session_id=None,
            endpoint_url="https://api.anthropic.com/v1/messages",
            request_body={}, response_body=make_anthropic_response(),
            status_code=200, latency_ms=100,
        )
        tokens = trace["llm_call"]["tokens"]
        self.assertEqual(tokens["prompt"],     8)
        self.assertEqual(tokens["completion"], 4)
        self.assertEqual(tokens["total"],      12)

    def test_missing_usage_returns_null_tokens(self):
        trace = self.builder.build_llm_call(
            customer_id="x", session_id=None,
            endpoint_url="https://self-hosted.internal/v1/chat",
            request_body={}, response_body={"result": "ok"},
            status_code=200, latency_ms=100,
        )
        tokens = trace["llm_call"]["tokens"]
        self.assertIsNone(tokens["prompt"])
        self.assertIsNone(tokens["completion"])
        self.assertIsNone(tokens["total"])

    # ── Resilience ────────────────────────────────────────────────────────────

    def test_unparseable_response_body_wrapped(self):
        trace = self.builder.build_llm_call(
            customer_id="x", session_id=None,
            endpoint_url="https://example.com",
            request_body={},
            response_body="not json at all",   # raw string
            status_code=200, latency_ms=100,
        )
        self.assertIn("raw", trace["llm_call"]["response_body"])

    def test_error_field_stored_on_failure(self):
        trace = self.builder.build_llm_call(
            customer_id="x", session_id=None,
            endpoint_url="https://example.com",
            request_body={}, response_body={},
            status_code=500, latency_ms=100,
            error="Internal Server Error",
        )
        self.assertEqual(trace["llm_call"]["error"], "Internal Server Error")

    def test_null_error_on_success(self):
        trace = self.builder.build_llm_call(
            customer_id="x", session_id=None,
            endpoint_url="https://example.com",
            request_body={}, response_body=make_openai_response(),
            status_code=200, latency_ms=100,
        )
        self.assertIsNone(trace["llm_call"]["error"])

    # ── tool_call builder ─────────────────────────────────────────────────────

    def test_tool_call_trace_structure(self):
        trace = self.builder.build_tool_call(
            customer_id="acme",
            agent_run_id="run-001",
            step_index=1,
            tool_name="verify_return_policy",
            tool_input={"product_id": "P1"},
            tool_output={"eligible": True},
            latency_ms=200,
        )
        self.assertEqual(trace["trace_type"], "tool_call")
        self.assertIsNone(trace["llm_call"])
        self.assertEqual(trace["tool_call"]["step_index"], 1)
        self.assertEqual(trace["tool_call"]["tool_name"], "verify_return_policy")
        self.assertEqual(trace["agent_run_id"], "run-001")


# ──────────────────────────────────────────────────────────────────────────────
# AsyncShipper tests
# ──────────────────────────────────────────────────────────────────────────────

class TestAsyncShipper(unittest.TestCase):

    def _run_local_server(self, host="127.0.0.1", port=19876):
        """Spin up a tiny HTTP server that records received payloads."""
        received = []

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length", 0))
                body   = self.rfile.read(length)
                received.append(json.loads(body))
                self.send_response(200)
                self.end_headers()

            def log_message(self, *args): pass  # suppress noise

        server = HTTPServer((host, port), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        return server, received

    def test_trace_delivered_to_ingest_endpoint(self):
        server, received = self._run_local_server(port=19876)
        try:
            shipper = AsyncShipper("http://127.0.0.1:19876")
            trace   = TraceBuilder().build_llm_call(
                customer_id="test", session_id=None,
                endpoint_url="https://api.openai.com/v1/chat/completions",
                request_body={}, response_body=make_openai_response(),
                status_code=200, latency_ms=300,
            )
            shipper.ship(trace)
            time.sleep(0.5)  # let the background thread complete
            self.assertEqual(len(received), 1)
            self.assertEqual(received[0]["customer_id"], "test")
            self.assertEqual(received[0]["trace_type"], "llm_call")
        finally:
            server.shutdown()

    def test_ship_does_not_block_caller(self):
        """ship() must return in under 50ms even if the server is slow."""
        shipper = AsyncShipper("http://127.0.0.1:19999")  # nothing listening here
        trace   = {"trace_id": "x", "customer_id": "test"}
        t0 = time.monotonic()
        shipper.ship(trace)
        elapsed_ms = (time.monotonic() - t0) * 1000
        self.assertLess(elapsed_ms, 50, "ship() blocked the caller")

    def test_shipper_silent_on_unreachable_endpoint(self):
        """No exception must escape even if the ingest API is unreachable."""
        shipper = AsyncShipper("http://127.0.0.1:19998")  # nothing listening
        trace   = {"trace_id": "x"}
        try:
            shipper.ship(trace)
            time.sleep(0.8)  # let retry exhaust
        except Exception as exc:
            self.fail(f"AsyncShipper raised an exception: {exc}")


# ──────────────────────────────────────────────────────────────────────────────
# PulseTracer + httpx integration tests
# ──────────────────────────────────────────────────────────────────────────────

class TestPulseTracerHttpx(unittest.TestCase):

    def setUp(self):
        try:
            import httpx
            self.httpx = httpx
        except ImportError:
            self.skipTest("httpx not installed")

    def _make_tracer(self, captured):
        """Return a PulseTracer whose shipper writes to `captured` instead of HTTP."""
        tracer = PulseTracer(ingest_url="http://nowhere", customer_id="test-co")
        tracer._shipper.ship = lambda trace: captured.append(trace)
        return tracer

    def _make_mock_transport(self, body: dict, status: int = 200):
        """
        Return an httpx.MockTransport that responds with the given body/status.
        Patching the transport (not client.send) means traced_send still fires.
        """
        import httpx

        def handler(request):
            return httpx.Response(status, json=body)

        return httpx.MockTransport(handler)

    def test_wrap_returns_same_client_type(self):
        captured = []
        tracer   = self._make_tracer(captured)
        client   = self.httpx.Client()
        wrapped  = tracer.wrap(client)
        self.assertIsInstance(wrapped, self.httpx.Client)

    def test_successful_call_captured(self):
        import httpx
        captured  = []
        transport = self._make_mock_transport(make_openai_response())
        tracer    = self._make_tracer(captured)
        client    = tracer.wrap(httpx.Client(transport=transport))

        client.post(
            "https://api.openai.com/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "Hi"}]},
        )

        self.assertEqual(len(captured), 1)
        trace = captured[0]
        self.assertEqual(trace["customer_id"], "test-co")
        self.assertEqual(trace["trace_type"],  "llm_call")
        self.assertEqual(trace["llm_call"]["status_code"], 200)
        self.assertEqual(trace["llm_call"]["endpoint_url"],
                         "https://api.openai.com/v1/chat/completions")

    def test_latency_is_positive_integer(self):
        import httpx
        captured  = []
        transport = self._make_mock_transport(make_openai_response())
        tracer    = self._make_tracer(captured)
        client    = tracer.wrap(httpx.Client(transport=transport))

        client.post("https://example.com", json={})

        self.assertGreaterEqual(captured[0]["llm_call"]["latency_ms"], 0)
        self.assertIsInstance(captured[0]["llm_call"]["latency_ms"], int)

    def test_session_id_passed_through(self):
        import httpx
        captured  = []
        transport = self._make_mock_transport(make_openai_response())
        tracer    = PulseTracer(
            ingest_url="http://nowhere",
            customer_id="test-co",
            session_id="sess-999",
        )
        tracer._shipper.ship = lambda t: captured.append(t)
        client = tracer.wrap(httpx.Client(transport=transport))

        client.post("https://example.com", json={})

        self.assertEqual(captured[0]["session_id"], "sess-999")

    def test_non_200_response_still_captured(self):
        import httpx
        captured  = []
        transport = self._make_mock_transport({"error": "rate limit"}, status=429)
        tracer    = self._make_tracer(captured)
        client    = tracer.wrap(httpx.Client(transport=transport))

        client.post("https://api.openai.com/v1/chat/completions", json={})

        self.assertEqual(len(captured), 1)
        self.assertEqual(captured[0]["llm_call"]["status_code"], 429)

    def test_exception_during_call_still_captured_and_reraised(self):
        import httpx

        def error_handler(request):
            raise httpx.ConnectError("timeout")

        captured  = []
        transport = httpx.MockTransport(error_handler)
        tracer    = self._make_tracer(captured)
        client    = tracer.wrap(httpx.Client(transport=transport))

        with self.assertRaises(httpx.ConnectError):
            client.post("https://example.com", json={})

        self.assertEqual(len(captured), 1)
        self.assertIsNotNone(captured[0]["llm_call"]["error"])

    def test_works_with_any_endpoint_url(self):
        """Provider-agnosticism: any URL must be captured identically."""
        import httpx
        captured = []
        tracer   = self._make_tracer(captured)

        urls = [
            "https://api.openai.com/v1/chat/completions",
            "https://api.anthropic.com/v1/messages",
            "https://my-llama.internal/v1/chat",
            "http://localhost:11434/api/generate",
        ]
        for url in urls:
            transport = self._make_mock_transport(make_openai_response())
            client    = tracer.wrap(httpx.Client(transport=transport))
            client.post(url, json={})

        self.assertEqual(len(captured), 4)
        recorded_urls = [t["llm_call"]["endpoint_url"] for t in captured]
        for url in urls:
            self.assertIn(url, recorded_urls)


# ──────────────────────────────────────────────────────────────────────────────
# PulseTracer.wrap_tool tests  (Phase 2 stub)
# ──────────────────────────────────────────────────────────────────────────────

class TestWrapTool(unittest.TestCase):

    def _make_tracer(self, captured):
        tracer = PulseTracer(ingest_url="http://nowhere", customer_id="acme")
        tracer._shipper.ship = lambda t: captured.append(t)
        return tracer

    def test_tool_result_captured(self):
        captured = []
        tracer   = self._make_tracer(captured)

        def check_order(order_id):
            return {"status": "delivered"}

        wrapped = tracer.wrap_tool(check_order, agent_run_id="run-001", step_index=0)
        result  = wrapped(order_id="ORD-9821")

        self.assertEqual(result, {"status": "delivered"})
        self.assertEqual(len(captured), 1)
        tc = captured[0]["tool_call"]
        self.assertEqual(tc["tool_name"],  "check_order")
        self.assertEqual(tc["step_index"], 0)
        self.assertEqual(captured[0]["agent_run_id"], "run-001")

    def test_tool_exception_captured_and_reraised(self):
        captured = []
        tracer   = self._make_tracer(captured)

        def bad_tool():
            raise ValueError("downstream error")

        wrapped = tracer.wrap_tool(bad_tool, agent_run_id="run-002", step_index=0)
        with self.assertRaises(ValueError):
            wrapped()

        self.assertEqual(len(captured), 1)
        self.assertIsNotNone(captured[0]["tool_call"]["error"])

    def test_tool_preserves_function_name(self):
        tracer = self._make_tracer([])
        def my_tool(): pass
        wrapped = tracer.wrap_tool(my_tool, agent_run_id="run-003", step_index=0)
        self.assertEqual(wrapped.__name__, "my_tool")


if __name__ == "__main__":
    unittest.main(verbosity=2)