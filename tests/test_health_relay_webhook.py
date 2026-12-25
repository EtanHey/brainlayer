"""The wake webhook against a real local listener: contents, privacy, failure and retry."""

import http.server
import json
import ssl
import subprocess
import threading
import time

import pytest

from tests import test_health_relay as core
from tests import test_health_relay_lifecycle as lifecycle
from tests.test_health_relay import _status
from tests.test_health_relay_lifecycle import _heard, _state, _tick, _write

relay, base = core.relay, lifecycle.env
SECRET = "/hooks/made-up-secret-path"


class Hook(http.server.BaseHTTPRequestHandler):
    def do_POST(self):
        body = self.rfile.read(int(self.headers["Content-Length"]))
        self.server.seen.append((self.path, dict(self.headers), json.loads(body)))
        self.server.answer(self)

    def do_GET(self):
        self.server.seen.append(("GET", {}, None))
        self.send_response(200)
        self.end_headers()

    def log_message(self, *args):
        pass


def _answer(code, **headers):
    def answer(handler):
        handler.send_response(code)
        for name, value in headers.items():
            handler.send_header(name, value)
        handler.end_headers()

    return answer


@pytest.fixture
def hook():
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Hook)
    server.daemon_threads = True
    server.block_on_close = False
    server.seen, server.answer = [], _answer(202)
    threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()
    yield server
    server.shutdown()
    server.server_close()


@pytest.fixture
def env(base, hook):
    env = base
    env["url"] = env["tmp"] / "wake-url"
    _set_url(env, f"http://127.0.0.1:{hook.server_port}{SECRET}")
    env["raw"]["wake"] = {"url_file": str(env["url"]), "after_seconds": 0}
    _write(env)
    return env


def _set_url(env, url, mode=0o600):
    env["url"].write_text(url + "\n")
    env["url"].chmod(mode)


def _assert_secret_kept(env, capfd):
    out, err = capfd.readouterr()
    written = [path.read_text() for path in (env["tmp"] / "state").iterdir()]
    for text in [out, err, env["primary"].read_text(), env["escalation"].read_text(), *written]:
        assert "made-up-secret" not in text and "127.0.0.1" not in text and str(env["url"]) not in text


def test_one_post_holds_only_host_classes_and_counts(relay, env, hook, capfd):
    assert _tick(relay, env, 1000, "mcp-transport", "backup-daily", "backup-snapshot") == 0
    [(path, headers, body)] = hook.seen
    assert path == SECRET and headers["Content-Type"] == "application/json"
    assert headers["User-Agent"] == "brainlayer-health-relay/1"
    assert body == {
        "hosts": [
            {
                "host": "studio",
                "blocked": ["job-alert:backup-daily", "job-alert:mcp-transport"],
                "still": [],
                "cleared": [],
                "counts": {"blocked": 2, "still": 0, "cleared": 0},
            }
        ]
    }
    assert _tick(relay, env, 1120, "mcp-transport", "backup-daily") == 0
    assert len(hook.seen) == 1 and _status(env)["wake_error"] is None
    _assert_secret_kept(env, capfd)


def test_repeat_and_end_are_posted(relay, env, hook):
    _tick(relay, env, 1000, "mcp-transport")
    _tick(relay, env, 1000 + 7200, "mcp-transport")
    _tick(relay, env, 1000 + 7320)
    _tick(relay, env, 1000 + 7320 + 1800)
    _tick(relay, env, 1000 + 7320 + 3600)
    kinds = [[k for k in ("blocked", "still", "cleared") if body["hosts"][0][k]] for _, _, body in hook.seen]
    assert kinds == [["blocked"], ["still"], ["cleared"]]


def test_the_event_is_on_disk_before_it_is_sent(relay, env, hook):
    on_disk = []

    def answer(handler):
        on_disk.extend(event["issue"] for event in _state(env)["wake_outbox"])
        _answer(204)(handler)

    hook.answer = answer
    assert _tick(relay, env, 1000, "mcp-transport") == 0
    assert on_disk == ["job-alert:mcp-transport"] and _state(env)["wake_outbox"] == []


def _hang(handler):
    time.sleep(3)


def _drip(handler):
    """Bytes keep arriving, so a per-read timeout never fires."""
    try:
        for _ in range(30):
            handler.wfile.write(b"H")
            handler.wfile.flush()
            time.sleep(0.1)
    except OSError:
        pass


@pytest.mark.parametrize(
    "answer,error",
    [
        (_answer(500), "wake-http-500"),
        (_answer(404), "wake-http-404"),
        (_answer(302, Location="/elsewhere"), "wake-http-302"),
        (_hang, "wake-timeout"),
        (_drip, "wake-timeout"),
        (None, "wake-failed"),
    ],
    ids=["500", "404", "redirect", "slow", "drip", "down"],
)
def test_a_failing_webhook_blocks_nobody_and_is_retried(relay, env, hook, monkeypatch, capfd, answer, error):
    monkeypatch.setattr(relay, "WAKE_TIMEOUT_SECONDS", 0.6 if error == "wake-timeout" else 5)
    env["raw"]["escalation"]["after_seconds"] = 0
    _write(env)
    good = env["url"].read_text().strip()
    if answer is None:
        _set_url(env, "http://127.0.0.1:9" + SECRET)
    else:
        hook.answer = answer
    started = time.monotonic()
    assert _tick(relay, env, 1000, "mcp-transport") == 1
    assert time.monotonic() - started < 2.5
    assert _status(env)["wake_error"] == _status(env)["error"] == error and _status(env)["pending"] == 1
    assert _heard(env) == _heard(env, "escalation") == ["blocked"]
    assert all(path != "GET" for path, _, _ in hook.seen)
    _assert_secret_kept(env, capfd)
    hook.answer, tried = _answer(202), len(hook.seen)
    monkeypatch.setattr(relay, "WAKE_TIMEOUT_SECONDS", 5)
    _set_url(env, good)
    assert _tick(relay, env, 1120, "mcp-transport") == 0
    assert len(hook.seen) == tried + 1 and _status(env)["pending"] == 0
    assert hook.seen[-1][2]["hosts"][0]["blocked"] == ["job-alert:mcp-transport"]


def test_a_failing_webhook_shows_even_when_the_primary_fails_too(relay, env, hook):
    assert _tick(relay, env, 900) == 0
    env["primary"].rename(env["tmp"] / "away")
    hook.answer = _answer(500)
    assert _tick(relay, env, 1000, "mcp-transport") == 1
    assert (_status(env)["error"], _status(env)["wake_error"]) == ("inbox-unavailable", "wake-http-500")
    hook.answer = _answer(202)
    assert _tick(relay, env, 1120, "mcp-transport") == 1
    assert _status(env)["wake_error"] is None and _state(env)["wake_outbox"] == []


def test_a_crash_between_the_post_and_its_receipt_sends_it_again(relay, env, hook, monkeypatch):
    real = relay._mark_told

    def crash(state, dest, *args):
        if dest == "wake":
            raise KeyboardInterrupt
        real(state, dest, *args)

    with monkeypatch.context() as patch:
        patch.setattr(relay, "_mark_told", crash)
        with pytest.raises(KeyboardInterrupt):
            _tick(relay, env, 1000, "mcp-transport")
    assert _tick(relay, env, 1120, "mcp-transport") == 0
    assert _tick(relay, env, 1240, "mcp-transport") == 0
    first, second = hook.seen
    # Documented: at least once. The same key lets a receiver that supports it drop the copy.
    assert first[2] == second[2]
    assert first[1]["Idempotency-Key"] == second[1]["Idempotency-Key"]


def test_an_alert_that_ends_before_the_webhook_recovers_is_not_sent(relay, env, hook):
    hook.answer = _answer(500)
    assert _tick(relay, env, 1000, "mcp-transport") == 1
    hook.answer = _answer(202)
    assert _tick(relay, env, 1120) == 0
    assert _tick(relay, env, 9000) == 0
    assert len(hook.seen) == 1


def _link(env):
    env["url"].rename(env["tmp"] / "real")
    env["url"].symlink_to("real")


@pytest.mark.parametrize(
    "spoil,error",
    [
        (lambda env: env["url"].chmod(0o640), "wake-url-file-not-private"),
        (lambda env: env["url"].chmod(0o604), "wake-url-file-not-private"),
        (lambda env: env["url"].rename(env["tmp"] / "gone"), "wake-url-file-unreadable"),
        (_link, "wake-url-file-unreadable"),
        (lambda env: _set_url(env, ""), "wake-url-invalid"),
        (lambda env: _set_url(env, "http://hooks.example.com" + SECRET), "wake-url-invalid"),
        (lambda env: _set_url(env, "file:///etc/hosts"), "wake-url-invalid"),
        (lambda env: _set_url(env, "https://hooks.example.com/a b"), "wake-url-invalid"),
        (lambda env: _set_url(env, "https://hooks.example.com:port/"), "wake-url-invalid"),
    ],
    ids=["group", "others", "missing", "symlink", "empty", "plain-http", "file", "space", "port"],
)
def test_an_unusable_url_file_stops_only_the_webhook(relay, env, hook, capfd, spoil, error):
    env["raw"]["escalation"]["after_seconds"] = 0
    _write(env)
    spoil(env)
    assert _tick(relay, env, 1000, "mcp-transport") == 1
    assert _status(env)["wake_error"] == error and hook.seen == []
    assert _heard(env) == _heard(env, "escalation") == ["blocked"]
    _assert_secret_kept(env, capfd)


@pytest.mark.parametrize("wake", [[], {}, {"url_file": "relative"}, {"url_file": "/x", "issues": ["("]}, "alias"])
def test_an_unsafe_wake_config_is_refused_before_any_write(relay, env, wake):
    env["raw"]["wake"] = {"url_file": str(env["primary"])} if wake == "alias" else wake
    _write(env)
    assert _tick(relay, env, 1000, "mcp-transport") == 2
    assert not (env["tmp"] / "state/state.json").exists() and _heard(env) == []


@pytest.fixture
def https_hook(hook, tmp_path):
    cert, key = tmp_path / "cert.pem", tmp_path / "key.pem"
    subprocess.run(
        ["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "2", "-subj", "/CN=localhost"]
        + ["-addext", "subjectAltName=DNS:localhost", "-keyout", str(key), "-out", str(cert)],
        check=True,
        capture_output=True,
    )
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.minimum_version = ssl.TLSVersion.TLSv1_2
    context.load_cert_chain(cert, key)
    hook.socket = context.wrap_socket(hook.socket, server_side=True)
    return cert


def test_an_untrusted_certificate_is_refused(relay, env, hook, https_hook):
    _set_url(env, f"https://localhost:{hook.server_port}{SECRET}")
    assert _tick(relay, env, 1000, "mcp-transport") == 1
    assert _status(env)["wake_error"] == "wake-certificate" and hook.seen == []


def test_nothing_below_tls_1_2_is_offered(relay, monkeypatch):
    def lax():
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        context.minimum_version = ssl.TLSVersion.MINIMUM_SUPPORTED  # The system Python allows TLS 1.0.
        return context

    monkeypatch.setattr(relay.ssl, "create_default_context", lax)
    assert relay._tls_context().minimum_version == ssl.TLSVersion.TLSv1_2


def test_an_end_the_webhook_never_took_is_dropped_when_the_fault_returns(relay, env, hook):
    _tick(relay, env, 1000, "mcp-transport")
    _tick(relay, env, 1120)
    hook.answer = _answer(500)
    assert _tick(relay, env, 3000) == 1
    hook.answer = _answer(202)
    assert _tick(relay, env, 3120, "mcp-transport") == 0
    sent = [{k: v for k, v in body["hosts"][0].items() if k in ("blocked", "cleared")} for _, _, body in hook.seen]
    alert = ["job-alert:mcp-transport"]
    assert sent == [
        {"blocked": alert, "cleared": []},
        {"blocked": [], "cleared": alert},
        {"blocked": alert, "cleared": []},
    ]


def test_a_repeat_the_webhook_never_took_is_not_sent_for_a_newer_episode(relay, env, hook):
    """The older relay leaves `wake_outbox` alone but may close and reopen the alert meanwhile."""
    _tick(relay, env, 1000, "mcp-transport")
    hook.answer = _answer(500)
    assert _tick(relay, env, 8200, "mcp-transport") == 1
    path, state = env["tmp"] / "state/state.json", _state(env)
    assert [event["kind"] for event in state["wake_outbox"]] == ["still"]
    state["hosts"]["studio"]["seq"] = 2
    episode = state["hosts"]["studio"]["episodes"]["job-alert:mcp-transport"]
    episode.update(seq=2, event_id=episode["event_id"].replace("-1-job", "-2-job"), escalated=False)
    path.write_text(json.dumps(state))
    hook.answer = _answer(202)
    assert _tick(relay, env, 8320, "mcp-transport") == 0
    assert hook.seen[-1][2]["hosts"][0]["counts"] == {"blocked": 1, "still": 0, "cleared": 0}


def test_a_repeat_the_webhook_never_took_is_not_sent_once_the_fault_is_not_seen(relay, env, hook, monkeypatch):
    _tick(relay, env, 1000, "mcp-transport")
    hook.answer = _answer(500)
    assert _tick(relay, env, 8200, "mcp-transport") == 1
    hook.answer, tried = _answer(202), len(hook.seen)
    with monkeypatch.context() as patch:
        patch.setattr(relay, "_snapshot", lambda *args: None)
        assert relay.run(env["config"], clock=lambda: 8320) == 0
    assert len(hook.seen) == tried
    assert _tick(relay, env, 8440, "mcp-transport") == 0
    assert hook.seen[-1][2]["hosts"][0]["still"] == ["job-alert:mcp-transport"]


def test_a_python_without_certificates_uses_the_system_ones_and_still_verifies(
    relay, env, hook, https_hook, monkeypatch
):
    # The python.org framework Python ships like this: verification on, nothing to verify against.
    monkeypatch.setattr(relay.ssl, "create_default_context", lambda: ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT))
    monkeypatch.setattr(relay, "SYSTEM_CA_FILE", str(https_hook))
    _set_url(env, f"https://localhost:{hook.server_port}{SECRET}")
    context = relay._tls_context()
    assert context.verify_mode == ssl.CERT_REQUIRED and context.check_hostname
    assert _tick(relay, env, 1000, "mcp-transport") == 0
    assert len(hook.seen) == 1
    _set_url(env, f"https://127.0.0.1:{hook.server_port}{SECRET}")  # Not the name on the certificate.
    assert _tick(relay, env, 1000 + 7200, "mcp-transport") == 1
    assert _status(env)["wake_error"] == "wake-certificate"
