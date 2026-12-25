"""Refresh persistence uses fake Google replies, never live credentials."""

import json
import subprocess
import sys
import threading
from datetime import UTC, datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest


@pytest.mark.parametrize("entry", ["loader", "status"])
@pytest.mark.parametrize(
    "changed, expiry_shift, should_write",
    [
        ("none", 0, False),
        ("access", 0, True),
        ("lifetime", 0, True),
        ("none", -61, True),
        ("none", -60, False),
        ("none", 60, False),
        ("none", 61, True),
    ],
)
def test_refresh_replaces_file_only_for_changed_access_facts(
    tmp_path, monkeypatch, changed, expiry_shift, should_write, entry
):
    import google.auth._helpers as helpers

    from brainlayer.drive_credentials import credential_status, load_credentials

    now = datetime(2026, 11, 10, tzinfo=UTC)
    monkeypatch.setattr(helpers, "utcnow", lambda: now.replace(tzinfo=None))
    token, client = tmp_path / "token.json", tmp_path / "client.json"
    token.write_text(
        json.dumps(
            {
                "access_token": "fake-access",
                "refresh_token": "fake-refresh",
                "expiry": (now + timedelta(hours=12)).replace(tzinfo=None).isoformat(),
            }
        )
    )
    token.chmod(0o600)
    client.write_text(
        json.dumps(
            {
                "installed": {
                    "token_uri": "https://example.invalid/token",
                    "client_id": "fake-id",
                    "client_secret": "fake-secret",
                }
            }
        )
    )
    if entry == "status" and changed != "lifetime":
        should_write = False  # A check saves only the grant's deadline: BrainBar re-checks on every replacement.
    before = token.read_bytes(), token.stat().st_ino, token.stat().st_mtime_ns
    calls = []

    def endpoint(**kwargs):
        assert kwargs["url"] == "https://example.invalid/token"
        calls.append(True)
        return SimpleNamespace(
            status=200,
            data=json.dumps(
                {
                    "access_token": "fake-new" if changed == "access" else "fake-access",
                    "expires_in": 43200 + expiry_shift,
                    **({"refresh_token_expires_in": 86400} if changed == "lifetime" else {}),
                }
            ).encode(),
        )

    first = None
    for _ in range(2):
        kwargs = dict(
            token_path=token,
            client_path=client,
            request_factory=lambda: endpoint,
            alert_reporter=lambda *_: None,
            now=now,
        )
        if entry == "loader":
            load_credentials(**kwargs, persist_refresh=True)
        else:
            status = credential_status(**kwargs)
            assert status["state"] in {"valid", "expiring"}
            assert status["saved_inode"] == (token.stat().st_ino if should_write and first is None else None)
        stamp = token.read_bytes(), token.stat().st_ino, token.stat().st_mtime_ns
        if first is None:
            first = stamp
        else:
            assert stamp == first
    assert len(calls) == 2
    after = token.read_bytes(), token.stat().st_ino, token.stat().st_mtime_ns
    if should_write:
        if changed == "access":
            assert json.loads(token.read_text())["access_token"] == "fake-new"
        elif changed == "lifetime":
            assert json.loads(token.read_text())["refresh_expires_at"] == (now + timedelta(days=1)).isoformat()
        else:
            assert (
                json.loads(token.read_text())["expiry"]
                == (now.replace(tzinfo=None) + timedelta(seconds=43200 + expiry_shift)).isoformat()
            )
        assert after != before
    else:
        assert after == before


def test_live_clock_same_token_shrinking_lifetime_never_rewrites(tmp_path, monkeypatch):
    import time

    from brainlayer import drive_credentials

    deadline = datetime.now(UTC).replace(tzinfo=None) + timedelta(hours=12)
    token, client = tmp_path / "token.json", tmp_path / "client.json"
    token.write_text(
        json.dumps({"access_token": "fake-access", "refresh_token": "fake-refresh", "expiry": deadline.isoformat()})
    )
    token.chmod(0o600)
    client.write_text(
        json.dumps(
            {
                "installed": {
                    "token_uri": "https://example.invalid/token",
                    "client_id": "fake-id",
                    "client_secret": "fake-secret",
                }
            }
        )
    )
    before = token.read_bytes(), token.stat().st_ino, token.stat().st_mtime_ns
    replies, writes = [], []
    atomic_write = drive_credentials._atomic_write

    def record_write(*args):
        writes.append(True)
        return atomic_write(*args)

    monkeypatch.setattr(drive_credentials, "_atomic_write", record_write)

    def endpoint(**kwargs):
        assert kwargs["url"] == "https://example.invalid/token"
        remaining = int((deadline - datetime.now(UTC).replace(tzinfo=None)).total_seconds())
        replies.append(remaining)
        return SimpleNamespace(
            status=200, data=json.dumps({"access_token": "fake-access", "expires_in": remaining}).encode()
        )

    for index in range(3):
        if index:
            time.sleep(1.1)
        status = drive_credentials.credential_status(
            token_path=token,
            client_path=client,
            request_factory=lambda: endpoint,
            alert_reporter=lambda *_: None,
        )
        assert status["state"] == "valid"
    assert len(replies) == 3 and replies[0] > replies[1] > replies[2]
    assert writes == []
    assert (token.read_bytes(), token.stat().st_ino, token.stat().st_mtime_ns) == before


@pytest.fixture
def fake_google(tmp_path):
    """A token endpoint on loopback for the unpatched command: a new access token per request."""
    state = SimpleNamespace(requests=0, extra=lambda: {}, on_request=lambda number: None)
    counter = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            with counter:
                state.requests += 1
                number = state.requests
            state.on_request(number)
            body = json.dumps({"access_token": f"invented-{number}", "expires_in": 3599, **state.extra()}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    state.token, state.client = tmp_path / "token.json", tmp_path / "client.json"
    state.token.write_text(json.dumps({"access_token": "invented-0", "refresh_token": "invented-refresh"}))
    state.token.chmod(0o600)
    installed = {
        "token_uri": f"http://127.0.0.1:{server.server_port}/token",
        "client_id": "invented-id",
        "client_secret": "invented-secret",
    }
    state.client.write_text(json.dumps({"installed": installed}))
    yield state
    server.shutdown()
    server.server_close()


@pytest.mark.parametrize("time_limited_grant", [False, True])
def test_the_status_command_leaves_a_healthy_token_file_alone(fake_google, tmp_path, monkeypatch, time_limited_grant):
    """BrainBar re-runs this command whenever the file is replaced, so a save per check is an endless loop."""
    deadline = datetime.now(UTC) + timedelta(days=5)
    if time_limited_grant:  # Google counts the seconds down, so the computed deadline moves a little each time.
        fake_google.extra = lambda: {"refresh_token_expires_in": int((deadline - datetime.now(UTC)).total_seconds())}
    monkeypatch.setenv("BRAINLAYER_DRIVE_TOKEN_PATH", str(fake_google.token))
    monkeypatch.setenv("BRAINLAYER_DRIVE_CLIENT_PATH", str(fake_google.client))
    monkeypatch.setenv("BRAINLAYER_JOB_ALERT_PATH", str(tmp_path / "job-alerts.json"))
    stamps, saved = [], []
    for _ in range(3):
        done = subprocess.run(
            [sys.executable, "-c", "from brainlayer.cli import app; app()", "backup", "auth", "--status", "--json"],
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert done.returncode == 0, done.stderr
        status = json.loads(done.stdout)
        assert status["state"] == "valid"
        saved.append(status.get("saved_inode"))
        stamps.append((fake_google.token.stat().st_ino, fake_google.token.stat().st_mtime_ns))
    assert fake_google.requests == 3  # every check still asks Google
    assert stamps[0] == stamps[1] == stamps[2]
    assert saved == [stamps[0][0] if time_limited_grant else None, None, None]
    assert json.loads(fake_google.token.read_text())["access_token"] == "invented-0"


def _hold_first_request(fake_google):
    asked, release = threading.Event(), threading.Event()

    def hold(number):
        if number == 1:
            asked.set()
            assert release.wait(30)

    fake_google.on_request = hold
    return asked, release


@pytest.mark.parametrize("check_first", [True, False])
def test_a_check_and_a_backup_job_at_once_keep_the_jobs_token(fake_google, check_first):
    """The token lock runs them one after the other; the check never replaces what the job saved."""
    from brainlayer.drive_credentials import credential_status, load_credentials

    kwargs = dict(token_path=fake_google.token, client_path=fake_google.client, alert_reporter=lambda *_: None)
    asked, release = _hold_first_request(fake_google)
    results = {}

    def job():
        results["job"] = load_credentials(**kwargs).token

    def check():
        results["check"] = credential_status(**kwargs)

    first, second = (check, job) if check_first else (job, check)
    threads = [threading.Thread(target=first), threading.Thread(target=second)]
    threads[0].start()
    assert asked.wait(30)
    threads[1].start()
    release.set()
    for thread in threads:
        thread.join(30)
    assert fake_google.requests == 2
    assert results["check"]["state"] == "valid"
    assert json.loads(fake_google.token.read_text())["access_token"] == results["job"]


def test_a_reconnect_during_a_check_survives_it_and_is_not_reported_as_the_checks_save(fake_google):
    from brainlayer.drive_credentials import _atomic_write, _token_lock, credential_status

    fake_google.extra = lambda: {"refresh_token_expires_in": 5 * 86400}
    asked, release = _hold_first_request(fake_google)
    kwargs = dict(token_path=fake_google.token, client_path=fake_google.client, alert_reporter=lambda *_: None)
    result = {}

    def reconnect():
        with _token_lock(fake_google.token):  # as authorize() saves
            _atomic_write(fake_google.token, {"access_token": "reconnected", "refresh_token": "new-refresh"})

    check = threading.Thread(target=lambda: result.update(credential_status(**kwargs)))
    other = threading.Thread(target=reconnect)
    check.start()
    assert asked.wait(30)
    other.start()
    release.set()
    check.join(30)
    other.join(30)
    assert json.loads(fake_google.token.read_text())["access_token"] == "reconnected"
    assert result["saved_inode"] not in (None, fake_google.token.stat().st_ino)


@pytest.mark.parametrize("minutes_left", [59, 25 * 60, None])
def test_a_job_never_goes_on_with_the_stored_access_token(fake_google, minutes_left):
    """A clock that was wrong during an earlier job leaves an expiry Google never gave; the token may be long dead."""
    from brainlayer.drive_credentials import load_credentials

    stored = json.loads(fake_google.token.read_text())
    if minutes_left is not None:
        stored["expiry"] = (datetime.now(UTC) + timedelta(minutes=minutes_left)).isoformat()
        fake_google.token.write_text(json.dumps(stored))
    creds = load_credentials(
        token_path=fake_google.token, client_path=fake_google.client, alert_reporter=lambda *_: None
    )
    assert fake_google.requests == 1  # a normal file (59 minutes) always cost one request
    assert creds.token == json.loads(fake_google.token.read_text())["access_token"] == "invented-1"


@pytest.mark.parametrize("moved, saves", [(61, True), (-61, True), (60, False), (-60, False)])
def test_a_check_saves_a_deadline_that_moved_by_more_than_a_minute(fake_google, moved, saves):
    from brainlayer.drive_credentials import credential_status

    now = datetime.now(UTC)
    deadline = now + timedelta(days=5)
    stored = json.loads(fake_google.token.read_text())
    stored["refresh_expires_at"] = deadline.isoformat()
    fake_google.token.write_text(json.dumps(stored))
    fake_google.extra = lambda: {"refresh_token_expires_in": 5 * 86400 + moved}
    status = credential_status(
        token_path=fake_google.token, client_path=fake_google.client, alert_reporter=lambda *_: None, now=now
    )
    expected = (deadline + timedelta(seconds=moved if saves else 0)).isoformat()
    assert json.loads(fake_google.token.read_text())["refresh_expires_at"] == status["expires_at"] == expected
    assert status["saved_inode"] == (fake_google.token.stat().st_ino if saves else None)


def _store_deadline(fake_google, deadline):
    stored = json.loads(fake_google.token.read_text())
    stored["refresh_expires_at"] = deadline.isoformat()
    fake_google.token.write_text(json.dumps(stored))


@pytest.mark.parametrize("seconds_left", [150, 30])
def test_close_to_the_deadline_googles_answer_wins(fake_google, seconds_left):
    """A minute of tolerance here would refuse a job Google still serves, or promise access that has ended."""
    from brainlayer.drive_credentials import DriveCredentialError, credential_status, load_credentials

    kwargs = dict(token_path=fake_google.token, client_path=fake_google.client, alert_reporter=lambda *_: None)
    now = datetime.now(UTC)
    _store_deadline(fake_google, now + timedelta(seconds=90))
    fake_google.extra = lambda: {"refresh_token_expires_in": seconds_left}
    status = credential_status(**kwargs, now=now)
    assert status["expires_at"] == (now + timedelta(seconds=seconds_left)).isoformat()
    assert status["days_left"] == pytest.approx(seconds_left / 86400)

    later = now + timedelta(seconds=95)
    if seconds_left == 150:
        fake_google.extra = lambda: {"refresh_token_expires_in": 55}
        assert load_credentials(**kwargs, now=later).token == "invented-2"
        assert fake_google.requests == 2
    else:
        with pytest.raises(DriveCredentialError, match="Drive access expired"):
            load_credentials(**kwargs, now=later)
        assert fake_google.requests == 1


def test_an_older_brainbar_does_not_loop_in_the_last_hour(fake_google):
    """It follows every replaced file with a new check about 5 s later, whoever replaced it."""
    from brainlayer.drive_credentials import credential_status

    start = datetime.now(UTC)
    deadline = start + timedelta(hours=1, seconds=40.7)
    _store_deadline(fake_google, deadline - timedelta(seconds=45))  # wrong, within the wide tolerance
    clock, checks, seconds, next_poll = start, 0, 0, 0
    while seconds < 3600:
        clock = start + timedelta(seconds=seconds)
        # Google's whole seconds, counted 0 to 3 s before this Mac reads them.
        reply = int((deadline - clock).total_seconds() + checks % 4)
        fake_google.extra = lambda reply=reply: {"refresh_token_expires_in": reply}
        status = credential_status(
            token_path=fake_google.token, client_path=fake_google.client, alert_reporter=lambda *_: None, now=clock
        )
        checks += 1
        if status["saved_inode"] is not None:
            seconds += 5
        else:
            next_poll += 1800
            seconds = max(seconds + 5, next_poll)
    print(f"LAST_HOUR checks={checks}")
    assert checks <= 4
    stored = datetime.fromisoformat(json.loads(fake_google.token.read_text())["refresh_expires_at"])
    assert abs((stored - deadline).total_seconds()) <= 5
