#!/usr/bin/env python3
"""strata-router: a small multi-GPU front router for `strata-server` replicas.

The router fronts N independent `strata-server` replicas (one per GPU) with a
single OpenAI-compatible endpoint.  On a rented multi-GPU box the memory
bandwidth per replica -- not the network -- is the bottleneck, so the router's
job is to keep every conversation pinned to one replica (so prompt-boundary
snapshots and prefix reuse pay off) while spreading unrelated work evenly.

Standard library only (http.server, http.client, urllib, argparse, hashlib,
threading, json).  It is deliberately a pure proxy: request bodies, methods,
query strings, status codes and response bodies are passed through verbatim,
including the top-level `model` field (every replica is started with the same
`--model-id`, so the model id must never be used to pick a replica).

Selection policy, in order:

1. Conversation affinity.  The conversation key is the value of the affinity
   header when present, otherwise a hash of the first system message's content
   plus the first user message's content (chat completions), or of the prompt
   prefix (/v1/completions).  With no header and no derivable content there is
   no key.  A key is mapped to a replica by rendezvous (highest-score) hashing
   of hash(key + replica_id) over the *full* replica set, so a replica that
   dies only moves the keys that were pinned to it, and every key deterministically
   picks the same replica while that replica is healthy.

2. Least-busy fallback.  When there is no key, or the affine replica is
   unhealthy, the healthy replica with the fewest in-flight requests is chosen;
   ties are broken by the stable hash order of the replica id.  In-flight counts
   include streaming responses until the last byte is written.
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import http.server
import json
import logging
import ssl
import sys
import threading
import time
import urllib.parse

__all__ = [
    "UpstreamError",
    "Replica",
    "Router",
    "create_server",
    "build_parser",
    "resolve_replica_urls",
    "main",
]

DEFAULT_CHUNK_SIZE = 65536

# Headers that are meaningful for one hop only and must not be replayed verbatim.
_HOP_BY_HOP = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "proxy-connection",
    "te",
    "trailer",
    "transfer-encoding",
    "upgrade",
}

# Request headers forwarded to the replica, plus the affinity headers (which are
# consumed for selection but still forwarded: harmless).
_FORWARD_REQUEST_HEADERS = {"content-type", "authorization", "accept"}

# The header that is always accepted as an alias for the configured affinity
# header (the configured default is "X-Strata-Conversation").
_ALIAS_AFFINITY_HEADER = "X-Session-Id"


class UpstreamError(Exception):
    """Raised when a replica cannot be reached before any response is sent."""

    def __init__(self, replica: "Replica", detail: str):
        super().__init__(f"{replica.url}: {detail}")
        self.replica = replica
        self.detail = detail


def _hash64(data: bytes) -> int:
    """A stable 64-bit hash (stable across process restarts, unlike hash())."""
    return int.from_bytes(hashlib.sha256(data).digest()[:8], "big")


def _content_text(content) -> str:
    """Extract the text of an OpenAI message `content` (str or parts list)."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict):
                text = item.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return "".join(parts)
    return str(content)


def _chat_body_key(body: bytes):
    """Hash of the first system + first user message content, or None."""
    try:
        obj = json.loads(body.decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        return None
    messages = obj.get("messages") if isinstance(obj, dict) else None
    if not isinstance(messages, list):
        return None
    system = None
    user = None
    for message in messages:
        if not isinstance(message, dict):
            continue
        role = message.get("role")
        if role == "system" and system is None:
            system = _content_text(message.get("content"))
        elif role == "user" and user is None:
            user = _content_text(message.get("content"))
        if system is not None and user is not None:
            break
    if system is None and user is None:
        return None
    combined = (system or "") + "\x00" + (user or "")
    return hashlib.sha256(combined.encode("utf-8")).hexdigest()


def _completion_body_key(body: bytes):
    """Hash of the /v1/completions prompt prefix, or None."""
    try:
        obj = json.loads(body.decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        return None
    prompt = obj.get("prompt") if isinstance(obj, dict) else None
    if isinstance(prompt, str):
        text = prompt
    elif isinstance(prompt, list):
        text = "".join(str(part) for part in prompt)
    else:
        return None
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class Replica:
    """One upstream `strata-server` and its health/in-flight bookkeeping."""

    def __init__(self, url: str):
        self.url = url
        self.id = url  # rendezvous identity (the normalized URL)
        parsed = urllib.parse.urlsplit(url)
        self.scheme = (parsed.scheme or "http").lower()
        self.host = parsed.hostname or ""
        if parsed.port is not None:
            self.port = parsed.port
        else:
            self.port = 443 if self.scheme == "https" else 80

        # Health state.  `healthy` starts False: an unknown replica is treated
        # as unhealthy for selection until the first probe answers.
        self.healthy = False
        self.consecutive_failures = 0
        self.last_ok_time = None  # monotonic clock seconds
        self.last_error = None
        self.inflight = 0

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"Replica({self.url!r}, healthy={self.healthy}, inflight={self.inflight})"


class Router:
    """Selection and health state shared by every request handler thread."""

    def __init__(
        self,
        replicas,
        affinity_header="X-Strata-Conversation",
        health_interval=2.0,
        health_timeout=0.5,
        connect_timeout=5.0,
        read_timeout=300.0,
        chunk_size=DEFAULT_CHUNK_SIZE,
        logger=None,
    ):
        self.replicas = [r if isinstance(r, Replica) else Replica(r) for r in replicas]
        self.affinity_header = affinity_header
        self.affinity_headers = []
        for name in (affinity_header, _ALIAS_AFFINITY_HEADER):
            if name and name not in self.affinity_headers:
                self.affinity_headers.append(name)
        self.health_interval = health_interval
        self.health_timeout = health_timeout
        self.connect_timeout = connect_timeout
        self.read_timeout = read_timeout
        self.chunk_size = chunk_size
        self.logger = logger or logging.getLogger("strata_router")
        self.lock = threading.Lock()
        self._stop_event = threading.Event()
        self._health_thread = None

    # -- rendezvous / selection --------------------------------------------

    def rendezvous_score(self, key: str, replica: "Replica") -> int:
        return _hash64(key.encode("utf-8") + replica.id.encode("utf-8"))

    def rendezvous(self, key: str):
        """Highest-score replica over the full replica set (health ignored)."""
        best = None
        best_score = None
        for replica in self.replicas:
            score = self.rendezvous_score(key, replica)
            if best is None or score > best_score:
                best = replica
                best_score = score
        return best

    def _least_busy(self, healthy):
        if not healthy:
            return None
        min_inflight = min(r.inflight for r in healthy)
        candidates = [r for r in healthy if r.inflight == min_inflight]
        # Deterministic tie-break: stable hash order of the replica id.
        candidates.sort(key=lambda r: _hash64(r.id.encode("utf-8")))
        return candidates[0]

    def _select(self, key, exclude):
        exclude = set(exclude or ())
        if key is not None:
            affine = self.rendezvous(key)
            if affine is not None and affine.healthy and affine not in exclude:
                return affine
            # The affine replica is unhealthy (or excluded): fall through to
            # least-busy among the healthy replicas.
        healthy = [r for r in self.replicas if r.healthy and r not in exclude]
        return self._least_busy(healthy)

    def reserve(self, key=None, exclude=None):
        """Choose a replica and atomically increment its in-flight count."""
        with self.lock:
            replica = self._select(key, exclude)
            if replica is not None:
                replica.inflight += 1
            return replica

    def release(self, replica):
        """Decrement a replica's in-flight count (after the last byte)."""
        with self.lock:
            if replica.inflight > 0:
                replica.inflight -= 1

    # -- conversation key ---------------------------------------------------

    def conversation_key(self, method, target_path, headers, body: bytes):
        # 1. Explicit affinity header (value used verbatim as the key).
        for name in self.affinity_headers:
            value = headers.get(name)
            if value:
                return value
        # 2. Body-derived key.
        if method == "POST":
            if target_path == "/v1/chat/completions":
                return _chat_body_key(body)
            if target_path == "/v1/completions":
                return _completion_body_key(body)
        return None

    # -- health -------------------------------------------------------------

    def start(self):
        """Start the background health-probe thread (idempotent)."""
        with self.lock:
            if self._health_thread is not None and self._health_thread.is_alive():
                return
            self._stop_event.clear()
            thread = threading.Thread(target=self._health_loop, name="strata-health", daemon=True)
            self._health_thread = thread
        thread.start()

    def stop(self):
        self._stop_event.set()
        thread = self._health_thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=self.health_timeout + 0.5)

    def _health_loop(self):
        # Probe immediately at startup so the "unknown" window is as short as
        # possible, then every --health-interval.
        while not self._stop_event.is_set():
            self.probe_once()
            self._stop_event.wait(self.health_interval)

    def probe_once(self):
        """Probe every replica once and update health state."""
        for replica in self.replicas:
            ok, error = self._probe(replica)
            with self.lock:
                if ok:
                    replica.healthy = True
                    replica.consecutive_failures = 0
                    replica.last_ok_time = time.monotonic()
                    replica.last_error = None
                else:
                    replica.consecutive_failures += 1
                    replica.last_error = error
                    # Unhealthy only after two consecutive failures; the initial
                    # (unknown) state is already unhealthy, so the first failure
                    # does not flip a healthy replica, the second does.
                    if replica.consecutive_failures >= 2:
                        replica.healthy = False
            self.logger.debug(
                "health probe url=%s ok=%s error=%s", replica.url, ok, error
            )

    def _probe(self, replica):
        conn = None
        try:
            conn = self._open_connection(replica, self.health_timeout, self.health_timeout)
            conn.request("GET", "/v1/health", headers={"Accept": "application/json"})
            resp = conn.getresponse()
            if resp.status == 200:
                resp.read()
                return True, None
            body = resp.read(512)
            return False, f"health returned {resp.status}: {body[:120]!r}"
        except Exception as exc:  # noqa: BLE001 - any failure is a probe failure
            return False, f"{type(exc).__name__}: {exc}"
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:  # noqa: BLE001
                    pass

    def snapshot(self, now=None):
        """Current health report (used by GET /health and /v1/health)."""
        now = time.monotonic() if now is None else now
        with self.lock:
            status = "ok" if all(r.healthy for r in self.replicas) else "degraded"
            replicas = []
            for replica in self.replicas:
                replicas.append(
                    {
                        "url": replica.url,
                        "healthy": replica.healthy,
                        "inflight": replica.inflight,
                        "last_error": replica.last_error,
                        "last_ok_age_s": (
                            round(now - replica.last_ok_time, 3)
                            if replica.last_ok_time is not None
                            else None
                        ),
                    }
                )
        return {"status": status, "replicas": replicas}

    # -- proxying -----------------------------------------------------------

    def _open_connection(self, replica, connect_timeout=None, read_timeout=None):
        connect_timeout = self.connect_timeout if connect_timeout is None else connect_timeout
        read_timeout = self.read_timeout if read_timeout is None else read_timeout
        if replica.scheme == "https":
            conn = http.client.HTTPSConnection(
                replica.host,
                replica.port,
                timeout=connect_timeout,
                context=ssl._create_unverified_context(),
            )
        else:
            conn = http.client.HTTPConnection(
                replica.host, replica.port, timeout=connect_timeout
            )
        conn.connect()
        conn.sock.settimeout(read_timeout)
        return conn

    def _forward_request_headers(self, incoming_headers):
        forwarded = {}
        affinity = {name.lower() for name in self.affinity_headers}
        for name, value in incoming_headers.items():
            lower = name.lower()
            if lower in _FORWARD_REQUEST_HEADERS or lower in affinity:
                forwarded[name] = value
        return forwarded

    def proxy(self, handler, replica, method, target, body):
        """Forward one request to `replica` and stream the response back.

        Raises UpstreamError only if the replica cannot be reached before any
        response bytes have been written to the client (so the caller can retry
        once).  Once the response has started, a client disconnect merely aborts
        the upstream request and returns normally.
        """
        conn = None
        try:
            conn = self._open_connection(replica)
        except Exception as exc:  # noqa: BLE001
            if conn is not None:
                try:
                    conn.close()
                except Exception:  # noqa: BLE001
                    pass
            raise UpstreamError(replica, f"connect failed: {type(exc).__name__}: {exc}") from exc

        try:
            headers = self._forward_request_headers(handler.headers)
            if method in ("GET", "HEAD"):
                conn.request(method, target, headers=headers)
            else:
                conn.request(method, target, body=body, headers=headers)
            resp = conn.getresponse()
        except Exception as exc:  # noqa: BLE001
            try:
                conn.close()
            except Exception:  # noqa: BLE001
                pass
            raise UpstreamError(replica, f"request failed: {type(exc).__name__}: {exc}") from exc

        # Response head reached the router: forward status + headers now.
        try:
            handler.write_upstream_response_head(resp)
        except Exception:  # noqa: BLE001 - client is gone before we could start
            try:
                conn.close()
            except Exception:  # noqa: BLE001
                pass
            return

        try:
            while True:
                chunk = resp.read1(self.chunk_size)
                if not chunk:
                    break
                handler.write_chunk(chunk)
        except Exception:  # noqa: BLE001 - client disconnected mid-stream
            pass
        finally:
            try:
                conn.close()
            except Exception:  # noqa: BLE001
                pass


class RouterHandler(http.server.BaseHTTPRequestHandler):
    """HTTP handler that routes to Router.proxy or the router's own endpoints."""

    protocol_version = "HTTP/1.1"
    router: Router = None  # injected by create_server()

    def log_message(self, fmt, *args):  # pragma: no cover
        self.router.logger.info("%s - %s", self.address_string(), fmt % args)

    # -- response helpers ---------------------------------------------------

    def write_upstream_response_head(self, resp):
        """Write the upstream status line and safe headers to the client."""
        # The router always ends a proxied response with Connection: close, so
        # ask the server loop to close the socket after this response instead of
        # waiting for a follow-up request on the same connection.
        self.close_connection = True
        self.send_response_only(resp.status, resp.reason)
        for name, value in resp.getheaders():
            lower = name.lower()
            if lower in _HOP_BY_HOP or lower in ("content-length", "transfer-encoding"):
                continue
            self.send_header(name, value)
        self.send_header("Connection", "close")
        self.end_headers()

    def write_chunk(self, chunk: bytes):
        self.wfile.write(chunk)
        self.wfile.flush()

    def send_json(self, status, obj):
        self.close_connection = True
        body = json.dumps(obj).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)
        self.wfile.flush()

    def send_openai_error(self, status, message, type_="server_error", code=None):
        error = {"message": message, "type": type_, "param": None, "code": code}
        self.send_json(status, {"error": error})

    # -- routing ------------------------------------------------------------

    def _target_path(self):
        return urllib.parse.urlsplit(self.path).path

    def _read_body(self) -> bytes:
        raw = self.headers.get("Content-Length")
        if raw is None:
            return b""
        try:
            length = int(raw)
        except ValueError:
            return b""
        if length <= 0:
            return b""
        return self.rfile.read(length)

    def _route(self):
        method = self.command
        path = self._target_path()

        if path in ("/health", "/v1/health") and method == "GET":
            self.send_json(200, self.router.snapshot())
            return

        if not path.startswith("/v1/"):
            self.send_openai_error(
                404, "unknown endpoint", "invalid_request_error", "not_found"
            )
            return

        body = self._read_body()
        key = self.router.conversation_key(method, path, self.headers, body)
        # /v1/models is proxied to the least-busy healthy replica (no merge).
        if method == "GET" and path == "/v1/models":
            key = None

        replica = self.router.reserve(key)
        if replica is None:
            self.send_openai_error(
                503, "no healthy replica available", "server_error", "no_replica_available"
            )
            return

        try:
            self.router.proxy(self, replica, method, self.path, body)
        except UpstreamError:
            self.router.release(replica)
            # One retry on the next healthy replica.
            retry = self.router.reserve(None, exclude=[replica])
            if retry is None:
                self.send_openai_error(
                    502, "all replicas unreachable", "server_error", "replica_unreachable"
                )
                return
            try:
                self.router.proxy(self, retry, method, self.path, body)
            except UpstreamError:
                self.router.release(retry)
                self.send_openai_error(
                    502, "replica unreachable", "server_error", "replica_unreachable"
                )
                return
            self.router.release(retry)
        else:
            self.router.release(replica)

    # -- verb dispatch (any common method under /v1/ is forwarded verbatim) --

    def do_GET(self):  # noqa: N802 - http.server dispatch convention
        self._route()

    def do_POST(self):  # noqa: N802
        self._route()

    def do_PUT(self):  # noqa: N802
        self._route()

    def do_DELETE(self):  # noqa: N802
        self._route()

    def do_PATCH(self):  # noqa: N802
        self._route()

    def do_OPTIONS(self):  # noqa: N802
        self._route()

    def do_HEAD(self):  # noqa: N802
        self._route()


def create_server(router: Router, host: str, port: int):
    """Build a ThreadingHTTPServer whose handler is bound to `router`."""
    handler = type(
        "BoundRouterHandler",
        (RouterHandler,),
        {"router": router},
    )
    server = http.server.ThreadingHTTPServer((host, port), handler)
    server.daemon_threads = True
    return server


# -- CLI --------------------------------------------------------------------


def build_parser():
    parser = argparse.ArgumentParser(
        prog="strata_router.py",
        description="Multi-GPU front router for strata-server replicas.",
    )
    parser.add_argument("--port", type=int, default=8020, help="listen port (default 8020)")
    parser.add_argument("--host", default="127.0.0.1", help="listen host (default 127.0.0.1)")
    parser.add_argument(
        "--replicas",
        default=None,
        metavar="URL,URL,...",
        help="comma-separated replica URLs",
    )
    parser.add_argument(
        "--replica",
        action="append",
        default=[],
        metavar="HOST:PORT",
        help="one replica (repeatable); scheme defaults to http://",
    )
    parser.add_argument(
        "--affinity-header",
        default="X-Strata-Conversation",
        help="affinity header (default X-Strata-Conversation; X-Session-Id is always accepted too)",
    )
    parser.add_argument(
        "--health-interval", type=float, default=2.0, help="health poll interval seconds (default 2.0)"
    )
    parser.add_argument(
        "--health-timeout", type=float, default=0.5, help="health probe timeout seconds (default 0.5)"
    )
    parser.add_argument(
        "--connect-timeout", type=float, default=5.0, help="upstream connect timeout seconds (default 5.0)"
    )
    parser.add_argument(
        "--read-timeout", type=float, default=300.0, help="upstream read timeout seconds (default 300)"
    )
    parser.add_argument(
        "--log-level", default="INFO", help="logging level (DEBUG/INFO/WARNING/ERROR)"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print the resolved configuration and exit 0",
    )
    return parser


def resolve_replica_urls(args):
    urls = []
    if args.replicas:
        urls.extend(part for part in args.replicas.split(",") if part.strip())
    urls.extend(part for part in args.replica if part.strip())
    urls = [part.strip() for part in urls]
    if not urls:
        raise SystemExit("error: no replicas specified (use --replicas or --replica)")
    normalized = []
    seen = set()
    for url in urls:
        if "://" not in url:
            url = "http://" + url
        if url in seen:
            continue
        seen.add(url)
        normalized.append(url)
    return normalized


def _describe_config(args, urls):
    return {
        "host": args.host,
        "port": args.port,
        "replicas": urls,
        "affinity_header": args.affinity_header,
        "health_interval": args.health_interval,
        "health_timeout": args.health_timeout,
        "connect_timeout": args.connect_timeout,
        "read_timeout": args.read_timeout,
        "log_level": args.log_level,
    }


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    urls = resolve_replica_urls(args)

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        stream=sys.stderr,
    )
    logger = logging.getLogger("strata_router")

    if args.dry_run:
        print(json.dumps(_describe_config(args, urls), indent=2))
        return 0

    router = Router(
        urls,
        affinity_header=args.affinity_header,
        health_interval=args.health_interval,
        health_timeout=args.health_timeout,
        connect_timeout=args.connect_timeout,
        read_timeout=args.read_timeout,
        logger=logger,
    )
    router.start()

    server = create_server(router, args.host, args.port)
    logger.info(
        "strata-router listening on %s:%d fronting %d replica(s)",
        args.host,
        args.port,
        len(urls),
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        router.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
