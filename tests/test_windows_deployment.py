"""Regression checks for persistent Funnel ownership and recovery."""
from contextlib import nullcontext
import os
from unittest.mock import Mock

import pytest

pytestmark = pytest.mark.skipif(os.name != "nt", reason="Windows deployment")
URL = "https://device.example.ts.net"


@pytest.fixture
def launcher(monkeypatch, tmp_path):
    from scripts import plant_doctor_launcher as module

    monkeypatch.setattr(module, "RUN", tmp_path)
    monkeypatch.setattr(module, "STATE", tmp_path / "status.json")
    monkeypatch.setattr(module, "STOP", tmp_path / "stop")
    monkeypatch.setattr(module, "FUNNEL_OWNER", tmp_path / "funnel-owner.txt")
    monkeypatch.setattr(module, "FUNNEL_URL", tmp_path / "funnel-url.txt")
    return module


def test_persistent_funnel_is_idempotent_and_stop_removes_only_its_route(launcher, monkeypatch):
    host = "device.example.ts.net:443"
    unrelated = {"TCP": {"8443": {"HTTPS": True}}}
    config = unrelated.copy()
    calls = []

    def run(_exe, *args):
        nonlocal config
        calls.append(args)
        if args[-1] == "off":
            config = unrelated.copy()
        else:
            config = {"TCP": {**unrelated["TCP"], "443": {"HTTPS": True}},
                      "Web": {host: {"Handlers": {"/": {"Proxy": launcher.FUNNEL_ORIGIN}}}},
                      "AllowFunnel": {host: True}}

    monkeypatch.setattr(launcher, "serve_config", lambda _exe: config)
    monkeypatch.setattr(launcher, "run_tailscale", run)
    monkeypatch.setattr(launcher, "tailscale_status", lambda _exe: {"state": "Running", "url": URL})
    monkeypatch.setattr(launcher, "tailscale_cli", lambda: "tailscale")
    launcher.ensure_funnel("tailscale", URL)
    launcher.ensure_funnel("tailscale", URL)
    launcher.stop()
    launcher.stop()
    assert calls == [
        ("funnel", "--bg", "--https=443", launcher.FUNNEL_ORIGIN),
        ("funnel", "--bg", "--https=443", launcher.FUNNEL_ORIGIN, "off"),
    ]
    assert config == unrelated
    assert launcher.STOP.exists()
    assert not launcher.FUNNEL_OWNER.exists()
    assert launcher.supervise("funnel") is None


def test_existing_port_443_is_preserved(launcher, monkeypatch):
    run = Mock()
    monkeypatch.setattr(launcher, "run_tailscale", run)
    config = {"Foreground": {"session": {"TCP": {"443": {"HTTPS": True}}}}}
    monkeypatch.setattr(launcher, "serve_config", lambda _exe: config)
    with pytest.raises(ValueError, match="port 443 is already configured"):
        launcher.ensure_funnel("tailscale", URL)
    run.assert_not_called()
    assert not launcher.FUNNEL_OWNER.exists()


def test_supervisor_recovers_after_connectivity_returns(launcher, monkeypatch):
    now = [0.0]
    samples = []
    expected = {"state": "Running", "magic_dns": True, "url": URL}

    def advance(seconds):
        now[0] += seconds
        if now[0] >= 45:
            launcher.STOP.touch()

    def reachable(url, *_args, **_kwargs):
        return url == launcher.FUNNEL_ORIGIN or 12 <= now[0] < 21 or now[0] >= 33

    def tailscale(_exe):
        return expected if reachable(URL) else {"state": "Stopped"}

    monkeypatch.setattr(launcher, "child_job", lambda: nullcontext())
    monkeypatch.setattr(launcher, "busy_port", lambda _port: False)
    monkeypatch.setattr(launcher, "health", reachable)
    monkeypatch.setattr(launcher, "protected_site", lambda *_args: True)
    monkeypatch.setattr(launcher, "tailscale_status", tailscale)
    monkeypatch.setattr(launcher, "time", Mock(monotonic=lambda: now[0], sleep=advance))
    monkeypatch.setattr(launcher, "save", lambda **state: samples.append(state))
    spawn = Mock(return_value=Mock(pid=42, **{"poll.return_value": None}))
    monkeypatch.setattr(launcher, "launch", spawn)
    install = Mock()
    monkeypatch.setattr(launcher, "ensure_funnel", install)

    launcher.supervise_children("funnel", "", None, "tailscale", None)

    assert [sample["public_verified"] for sample in samples if sample["local_healthy"]] == [
        False, True, False, True,
    ]
    assert all(sample["url"] == URL for sample in samples if sample["public_verified"])
    assert launcher.read_url(launcher.FUNNEL_URL) == URL
    assert install.call_count >= 2
    spawn.assert_called_once()
