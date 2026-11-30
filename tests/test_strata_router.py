#!/usr/bin/env python3
"""Unit tests for the multi-GPU front router (apps/strata_router.py).

Runnable directly:

    python3 tests/test_strata_router.py

The tests spin fake `strata-server` replicas with stdlib
`http.server.ThreadingHTTPServer` in threads and drive the real router against
them over 127.0.0.1 only.  No network outside loopback, no sleeps longer than
~1s, total runtime well under ~20s.
"""

import http.client
import http.server
import io
import json
import logging
import os
import socket
import sys
import threading
import time
import unittest
import urllib.parse
from contextlib import redirect_stdout

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "apps"))

import strata_router  # noqa: E402


class FakeReplica:
    """A minimal strata-server stand-in that echoes which replica answered."""

    def __init__(self, replica_id):
        self.id = replica_id
        self.down = False      # /v1/health answers 500
        self.flaky = False     # /v1/health accepts then closes mid-response
        self.stream_sent_first = threading.Event()
        self.stream_sent_last = threading.Event()
        self.stream_bytes = bytearray()
        self.requests = []
        self.server = None
        self.thread = None
        self.url = None

    def start(self):
        handler = self._make_handler()
        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
        self.server.daemon_threads = True
        self.thread = threading.Thread(
            target=self.server.serve_forever,
            args=(0.01,),  # small poll interval keeps shutdown() fast
            name=f"fake-{self.id}",
            daemon=True,
        )
        self.thread.start()
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"

    def stop(self):
        server, thread = self.server, self.thread
        self.server = None
        self.thread = None
        if server is not None:
            server.shutdown()
            server.server_close()
        if thread is not None:
            thread.join(timeout=2.0)

    def _make_handler(self):
        replica = self

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):  # silence request logging
                pass

            def _read_body(self):
                raw = self.headers.get("Content-Length")
                if raw is None:
                    return b""
                n = int(raw)
                return self.rfile.read(n) if n else b""

            def _json(self, status, obj):
                body = json.dumps(obj).encode("utf-8")
                self.close_connection = True
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(body)
                self.wfile.flush()

            def _stream(self):
                qs = urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query)
                chunks = int(qs.get("chunks", ["5"])[0])
                delay = float(qs.get("delay", ["0.05"])[0])
                self.close_connection = True
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()

                def emit(payload: bytes):
                    replica.stream_bytes.extend(payload)
                    self.wfile.write(payload)
                    self.wfile.flush()

                # First event immediately, then the rest paced out, so a test can
                # observe the first chunk before the upstream finishes.
                emit(("data: %s\n\n" % json.dumps({"replica": replica.id, "seq": 0})).encode())
                replica.stream_sent_first.set()
                for i in range(1, chunks):
                    time.sleep(delay)
                    emit(("data: %s\n\n" % json.dumps({"replica": replica.id, "seq": i})).encode())
                emit(b"data: [DONE]\n\n")
                replica.stream_sent_last.set()

            def _health(self):
                if replica.flaky:
                    # Accept the connection, send a response head promising a
                    # body, then close without it: a mid-response reset that
                    # must count as a failed probe without killing the loop.
                    self.close_connection = True
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", "100")
                    self.end_headers()
                    self.connection.close()
                    return
                if replica.down:
                    self.close_connection = True
                    self.send_response(500)
                    self.send_header("Content-Length", "0")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    return
                self._json(200, {"status": "ok"})

            def _handle(self):
                path = urllib.parse.urlsplit(self.path).path
                if path == "/v1/health":
                    self._health()
                    return
                if path == "/v1/stream":
                    self._stream()
                    return
                # Echo identity for any other /v1/ path (chat/completions,
                # completions, models, echo, tokenize, ...): the router must
                # forward it verbatim without interpreting the body.
                body = self._read_body()
                replica.requests.append((self.command, self.path, body))
                obj = {"replica": replica.id, "path": self.path, "method": self.command}
                try:
                    obj["body"] = json.loads(body.decode("utf-8")) if body else None
                except (ValueError, UnicodeDecodeError):
                    obj["body"] = None
                for name in ("X-Strata-Conversation", "X-Session-Id"):
                    value = self.headers.get(name)
                    if value is not None:
                        obj[name] = value
                self._json(200, obj)

            def do_GET(self):
                self._handle()

            def do_POST(self):
                self._handle()

            def do_PUT(self):
                self._handle()

            def do_OPTIONS(self):
                self._handle()

        return Handler


def request(port, method, path, body=None, headers=None, timeout=10.0):
    """One blocking HTTP request to the router; returns (status, headers, body)."""
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        conn.request(method, path, body=body, headers=dict(headers or {}))
        resp = conn.getresponse()
        data = resp.read()
        return resp.status, dict(resp.getheaders()), data
    finally:
        conn.close()


class RouterTestCase(unittest.TestCase):
    def setUp(self):
        self.logger = logging.getLogger("strata_router_test")
        self.logger.setLevel(logging.CRITICAL)
        self._dead_sockets = []
        self.fakes = [FakeReplica(f"r{i}") for i in range(4)]
        for fake in self.fakes:
            fake.start()
        self.urls = [fake.url for fake in self.fakes]
        self.url_to_fake = {fake.url: fake for fake in self.fakes}
        self.router = strata_router.Router(
            self.urls,
            affinity_header="X-Strata-Conversation",
            health_interval=0.05,
            health_timeout=0.3,
            connect_timeout=0.5,
            read_timeout=5.0,
            logger=self.logger,
        )
        self.server = strata_router.create_server(self.router, "127.0.0.1", 0)
        self.server_thread = threading.Thread(
            target=self.server.serve_forever, args=(0.01,), daemon=True
        )
        self.server_thread.start()
        self.port = self.server.server_address[1]
        # Drive one probe round so every replica is known-healthy.
        self.router.probe_once()
        self.assertTrue(all(r.healthy for r in self.router.replicas))

    def tearDown(self):
        self.router.stop()
        self.server.shutdown()
        self.server.server_close()
        for fake in self.fakes:
            fake.stop()
        for sock in self._dead_sockets:
            try:
                sock.close()
            except OSError:
                pass

    # -- helpers ------------------------------------------------------------

    def _fake_id(self, replica):
        fake = self.url_to_fake.get(replica.url)
        return fake.id if fake is not None else replica.id

    def _key_for(self, router, replica, prefix="k"):
        for i in range(1000):
            candidate = f"{prefix}-{i}"
            if router.rendezvous(candidate) is replica:
                return candidate
        raise AssertionError(f"no key found pinning to {replica.url}")

    def _dead_replica(self):
        """A Replica whose address refuses connections (bound, never listening)."""
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.bind(("127.0.0.1", 0))
        self._dead_sockets.append(sock)
        replica = strata_router.Replica(f"http://127.0.0.1:{sock.getsockname()[1]}")
        replica.healthy = True  # stale health state: was up, just crashed
        return replica

    def _new_router_server(self, replicas):
        router = strata_router.Router(
            replicas,
            affinity_header="X-Strata-Conversation",
            health_interval=0.05,
            health_timeout=0.3,
            connect_timeout=0.5,
            read_timeout=5.0,
            logger=self.logger,
        )
        server = strata_router.create_server(router, "127.0.0.1", 0)
        thread = threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True)
        thread.start()
        return router, server, thread, server.server_address[1]

    # -- required coverage --------------------------------------------------

    def test_affinity_stability_same_key_same_replica(self):
        key = "conversation-abc-123"
        body = json.dumps(
            {"model": "m", "messages": [{"role": "user", "content": "hello"}]}
        ).encode()
        seen = set()
        for _ in range(20):
            status, _, data = request(
                self.port,
                "POST",
                "/v1/chat/completions",
                body=body,
                headers={"Content-Type": "application/json", "X-Strata-Conversation": key},
            )
            self.assertEqual(status, 200)
            seen.add(json.loads(data.decode())["replica"])
        self.assertEqual(len(seen), 1)

    def test_header_affinity_overrides_body_hash(self):
        body = json.dumps(
            {
                "model": "m",
                "messages": [
                    {"role": "system", "content": "you are helpful"},
                    {"role": "user", "content": "hi there"},
                ],
            }
        ).encode()
        # Without a header the key derives from the body.
        status, _, data = request(
            self.port,
            "POST",
            "/v1/chat/completions",
            body=body,
            headers={"Content-Type": "application/json"},
        )
        self.assertEqual(status, 200)
        body_replica_id = json.loads(data.decode())["replica"]

        body_key = strata_router._chat_body_key(body)
        body_replica = self.router.rendezvous(body_key)
        self.assertEqual(self._fake_id(body_replica), body_replica_id)

        # Pick a header value whose rendezvous pick is a different replica.
        override_key = None
        override_replica = None
        for i in range(1000):
            candidate = f"override-{i}"
            chosen = self.router.rendezvous(candidate)
            if chosen is not body_replica:
                override_key = candidate
                override_replica = chosen
                break
        self.assertIsNotNone(override_key)

        status, _, data = request(
            self.port,
            "POST",
            "/v1/chat/completions",
            body=body,
            headers={
                "Content-Type": "application/json",
                "X-Strata-Conversation": override_key,
            },
        )
        self.assertEqual(status, 200)
        obj = json.loads(data.decode())
        self.assertEqual(obj["replica"], self._fake_id(override_replica))
        self.assertNotEqual(obj["replica"], body_replica_id)
        # The affinity header is forwarded verbatim too.
        self.assertEqual(obj.get("X-Strata-Conversation"), override_key)

    def test_key_distribution_not_degenerate(self):
        used = set()
        for i in range(200):
            key = f"dist-{i}"
            status, _, data = request(
                self.port,
                "POST",
                "/v1/chat/completions",
                body=json.dumps(
                    {"model": "m", "messages": [{"role": "user", "content": "x"}]}
                ).encode(),
                headers={"Content-Type": "application/json", "X-Strata-Conversation": key},
            )
            self.assertEqual(status, 200)
            used.add(json.loads(data.decode())["replica"])
        self.assertGreater(len(used), 1)

    def test_unhealthy_replica_skipped_and_healthy_keeps_serving(self):
        victim = self.router.replicas[0]
        survivor = self.router.replicas[1]
        victim_key = self._key_for(self.router, victim, "victim")
        survivor_key = self._key_for(self.router, survivor, "survivor")

        # Sanity: survivor key currently lands on the survivor.
        status, _, data = request(
            self.port,
            "POST",
            "/v1/chat/completions",
            body=json.dumps({"model": "m", "messages": [{"role": "user", "content": "x"}]}).encode(),
            headers={"Content-Type": "application/json", "X-Strata-Conversation": survivor_key},
        )
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(data.decode())["replica"], self.fakes[1].id)

        # Mark the victim unhealthy (needs two consecutive failed probes).
        self.fakes[0].down = True
        self.router.probe_once()
        self.router.probe_once()
        self.assertFalse(victim.healthy)

        # The victim's own key is served by a healthy replica (not the victim).
        status, _, data = request(
            self.port,
            "POST",
            "/v1/chat/completions",
            body=json.dumps({"model": "m", "messages": [{"role": "user", "content": "x"}]}).encode(),
            headers={"Content-Type": "application/json", "X-Strata-Conversation": victim_key},
        )
        self.assertEqual(status, 200)
        self.assertNotEqual(json.loads(data.decode())["replica"], self.fakes[0].id)

        # A key pinned to a healthy replica keeps serving it.
        status, _, data = request(
            self.port,
            "POST",
            "/v1/chat/completions",
            body=json.dumps({"model": "m", "messages": [{"role": "user", "content": "x"}]}).encode(),
            headers={"Content-Type": "application/json", "X-Strata-Conversation": survivor_key},
        )
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(data.decode())["replica"], self.fakes[1].id)

    def test_least_busy_selection_with_no_key(self):
        target = self.router.replicas[0]
        pin_key = self._key_for(self.router, target, "pin")

        results = {}
        errors = []

        def run_stream(i):
            try:
                conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=15)
                conn.request(
                    "POST",
                    "/v1/stream?chunks=20&delay=0.05",
                    body=b"{}",
                    headers={
                        "Content-Type": "application/json",
                        "X-Strata-Conversation": pin_key,
                    },
                )
                resp = conn.getresponse()
                results[i] = resp.read1(65536)  # first chunk confirms the stream is live
                while resp.read1(65536):
                    pass
                conn.close()
            except Exception as exc:  # pragma: no cover - surfaced below
                errors.append(exc)

        threads = [threading.Thread(target=run_stream, args=(i,)) for i in range(3)]
        for thread in threads:
            thread.start()

        # Wait until the router reports all three streams in-flight on the pinned
        # replica.
        deadline = time.monotonic() + 8.0
        while time.monotonic() < deadline and target.inflight < 3:
            time.sleep(0.01)
        self.assertEqual(target.inflight, 3, f"stream errors: {errors}")
        self.assertEqual(len(results), 3)

        # A request with no key must now avoid the busy pinned replica.
        status, _, data = request(
            self.port,
            "POST",
            "/v1/echo",
            body=b"{}",
            headers={"Content-Type": "application/json"},
        )
        self.assertEqual(status, 200)
        self.assertNotEqual(json.loads(data.decode())["replica"], self.fakes[0].id)

        for thread in threads:
            thread.join(timeout=10)
        self.assertFalse(any(thread.is_alive() for thread in threads))

    def test_streaming_passthrough_first_chunk_before_finish(self):
        pin_key = self._key_for(self.router, self.router.replicas[0], "stream")
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        conn.request(
            "POST",
            "/v1/stream?chunks=2&delay=0.4",
            body=b"{}",
            headers={"Content-Type": "application/json", "X-Strata-Conversation": pin_key},
        )
        resp = conn.getresponse()
        self.assertEqual(resp.status, 200)
        self.assertEqual(resp.getheader("Content-Type"), "text/event-stream")

        first = resp.read1(65536)
        self.assertTrue(first)
        # The client saw the first event while the upstream has not finished.
        self.assertFalse(self.fakes[0].stream_sent_last.is_set())

        body = first
        while True:
            chunk = resp.read1(65536)
            if not chunk:
                break
            body += chunk
        conn.close()

        self.assertTrue(self.fakes[0].stream_sent_last.is_set())
        # Exact bytes and order are preserved.
        self.assertEqual(body, bytes(self.fakes[0].stream_bytes))

    def test_503_when_nothing_healthy(self):
        # Actually stop the fake servers so probes hit a refused connection --
        # this is the case that must flip the healthy flag, not crash the probe
        # thread.
        for fake in self.fakes:
            fake.stop()
        self.router.probe_once()
        self.router.probe_once()
        self.assertTrue(all(not r.healthy for r in self.router.replicas))

        status, _, data = request(
            self.port,
            "POST",
            "/v1/chat/completions",
            body=json.dumps({"model": "m", "messages": [{"role": "user", "content": "x"}]}).encode(),
            headers={"Content-Type": "application/json"},
        )
        self.assertEqual(status, 503)
        self.assertEqual(json.loads(data.decode())["error"]["code"], "no_replica_available")

    def test_killed_replica_flips_unhealthy_and_is_skipped(self):
        victim = self.router.replicas[0]
        victim_key = self._key_for(self.router, victim, "kill")

        # Run the real background health thread on a short interval.
        self.router.health_interval = 0.05
        self.router.start()
        # Stop the victim's server: its port now refuses connections.
        self.fakes[0].stop()

        # Two consecutive failed probes must flip healthy to False.
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and victim.healthy:
            time.sleep(0.02)
        self.assertFalse(victim.healthy, "healthy flag did not flip after failed probes")
        self.assertGreaterEqual(victim.consecutive_failures, 2)

        # Selection must no longer hand the victim's own key to the victim.
        chosen = self.router.reserve(victim_key)
        try:
            self.assertIsNot(chosen, victim)
            self.assertTrue(chosen.healthy)
        finally:
            self.router.release(chosen)

        # And a real request pinned to the killed replica still gets an answer
        # from one of the healthy survivors.
        status, _, data = request(
            self.port,
            "POST",
            "/v1/chat/completions",
            body=json.dumps({"model": "m", "messages": [{"role": "user", "content": "x"}]}).encode(),
            headers={"Content-Type": "application/json", "X-Strata-Conversation": victim_key},
        )
        self.assertEqual(status, 200)
        self.assertNotEqual(json.loads(data.decode())["replica"], self.fakes[0].id)

    def test_flaky_probe_counts_failure_and_loop_survives(self):
        flaky = self.router.replicas[0]
        steady = self.router.replicas[1]
        self.fakes[0].flaky = True

        self.router.health_interval = 0.05
        self.router.start()

        # The flaky replica accepts the connection and closes mid-response: the
        # probe must count it as a failure and flip it unhealthy.
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and flaky.healthy:
            time.sleep(0.02)
        self.assertFalse(flaky.healthy, "flaky replica did not flip unhealthy")
        self.assertGreaterEqual(flaky.consecutive_failures, 2)

        # The probe loop is still running: the steady replica keeps getting
        # probed, so its last success is never more than a few intervals old.
        self.assertTrue(steady.healthy)
        self.assertLess(time.monotonic() - steady.last_ok_time, 0.5)

    def test_502_and_retry_on_dead_replica(self):
        alive = FakeReplica("r-alive")
        alive.start()
        self.addCleanup(alive.stop)
        dead = self._dead_replica()
        alive_replica = strata_router.Replica(alive.url)
        alive_replica.healthy = True
        router, server, thread, port = self._new_router_server([dead, alive_replica])
        self.addCleanup(server.shutdown)
        self.addCleanup(server.server_close)

        pin_key = self._key_for(router, dead, "dead")
        status, _, data = request(
            port,
            "POST",
            "/v1/echo",
            body=b"{}",
            headers={"Content-Type": "application/json", "X-Strata-Conversation": pin_key},
        )
        # The affine replica is dead: the router retries the next healthy one.
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(data.decode())["replica"], "r-alive")

    def test_502_when_retry_also_fails(self):
        dead1 = self._dead_replica()
        dead2 = self._dead_replica()
        router, server, thread, port = self._new_router_server([dead1, dead2])
        self.addCleanup(server.shutdown)
        self.addCleanup(server.server_close)

        status, _, data = request(
            port,
            "POST",
            "/v1/echo",
            body=b"{}",
            headers={"Content-Type": "application/json"},
        )
        self.assertEqual(status, 502)
        self.assertEqual(json.loads(data.decode())["error"]["code"], "replica_unreachable")

    def test_inflight_returns_to_zero_after_stream_ends(self):
        pin_key = self._key_for(self.router, self.router.replicas[0], "inflight")
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        conn.request(
            "POST",
            "/v1/stream?chunks=3&delay=0.02",
            body=b"{}",
            headers={"Content-Type": "application/json", "X-Strata-Conversation": pin_key},
        )
        resp = conn.getresponse()
        while resp.read1(65536):
            pass
        conn.close()

        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            if sum(r.inflight for r in self.router.replicas) == 0:
                break
            time.sleep(0.01)
        self.assertEqual(sum(r.inflight for r in self.router.replicas), 0)

        # Also visible through the router's own /health endpoint.
        status, _, data = request(self.port, "GET", "/health")
        self.assertEqual(status, 200)
        obj = json.loads(data.decode())
        self.assertEqual(obj["status"], "ok")
        self.assertEqual(sum(r["inflight"] for r in obj["replicas"]), 0)

    # -- router's own endpoints and config ----------------------------------

    def test_health_endpoint_shape_and_degraded(self):
        status, _, data = request(self.port, "GET", "/health")
        self.assertEqual(status, 200)
        obj = json.loads(data.decode())
        self.assertEqual(obj["status"], "ok")
        self.assertEqual(len(obj["replicas"]), 4)
        for entry in obj["replicas"]:
            self.assertEqual(
                set(entry),
                {"url", "healthy", "inflight", "last_error", "last_ok_age_s"},
            )
            self.assertTrue(entry["healthy"])

        self.fakes[0].down = True
        self.router.probe_once()
        self.router.probe_once()
        status, _, data = request(self.port, "GET", "/v1/health")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(data.decode())["status"], "degraded")

    def test_unknown_replica_is_unhealthy_until_first_probe(self):
        fake = FakeReplica("r-unknown")
        fake.start()
        self.addCleanup(fake.stop)
        router, server, thread, port = self._new_router_server([fake.url])
        self.addCleanup(server.shutdown)
        self.addCleanup(server.server_close)

        # No probe has run: unknown state selects as unhealthy.
        status, _, data = request(
            port,
            "POST",
            "/v1/echo",
            body=b"{}",
            headers={"Content-Type": "application/json"},
        )
        self.assertEqual(status, 503)
        self.assertEqual(json.loads(data.decode())["error"]["code"], "no_replica_available")

        router.probe_once()
        status, _, data = request(
            port,
            "POST",
            "/v1/echo",
            body=b"{}",
            headers={"Content-Type": "application/json"},
        )
        self.assertEqual(status, 200)

    def test_dry_run_prints_config_and_exits_zero(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = strata_router.main(
                [
                    "--dry-run",
                    "--host",
                    "0.0.0.0",
                    "--port",
                    "8020",
                    "--replicas",
                    "http://127.0.0.1:8080,http://127.0.0.1:8081",
                ]
            )
        self.assertEqual(rc, 0)
        config = json.loads(buf.getvalue())
        self.assertEqual(config["host"], "0.0.0.0")
        self.assertEqual(config["port"], 8020)
        self.assertEqual(
            config["replicas"],
            ["http://127.0.0.1:8080", "http://127.0.0.1:8081"],
        )

    def test_models_proxied_to_least_busy_replica(self):
        status, _, data = request(self.port, "GET", "/v1/models")
        self.assertEqual(status, 200)
        obj = json.loads(data.decode())
        self.assertIn(obj["replica"], [fake.id for fake in self.fakes])
        self.assertEqual(obj["path"], "/v1/models")


if __name__ == "__main__":
    unittest.main(verbosity=2)
