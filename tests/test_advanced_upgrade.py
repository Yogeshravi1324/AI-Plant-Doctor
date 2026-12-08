"""Regressions for identification, provider fallback, and multi-user safeguards."""
import asyncio
import os
from unittest.mock import MagicMock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image
import pytest

from src.ai.vision.gemini_service import GeminiUnavailable, ModelFailover
from src.ai.vision.identification import reconcile
from src.ai.vision.plantnet import PlantNetService
from src.api.schemas import IdentificationCandidate, PlantNetEvidence, VisionAssessment
from src.api.security import RequestGuard


def test_plantnet_parses_and_caches_candidates():
    response = MagicMock(status_code=200)
    response.__enter__.return_value = response
    response.json.return_value = {"results": [
        {"score": 0.81, "species": {"scientificNameWithoutAuthor": "Azadirachta indica", "commonNames": ["Neem"]}},
        {"score": 0.19, "species": {"scientificNameWithoutAuthor": "Melia azedarach", "commonNames": ["Chinaberry"]}},
    ]}
    service = PlantNetService("test-only")
    image = Image.new("RGB", (400, 400))
    with patch("src.ai.vision.plantnet.requests.post", return_value=response) as post:
        first = service.identify([image])
        assert service.identify([image]) == first
    assert post.call_count == 1
    assert len(post.call_args.kwargs["files"]) == 1
    assert first.candidates[0].scientific_name == "Azadirachta indica"
    assert first.candidates[1].score == 0.19


def test_plantnet_missing_key_and_quota():
    image = Image.new("RGB", (32, 32))
    response = MagicMock(status_code=429, headers={"Retry-After": "120"})
    response.__enter__.return_value = response
    service = PlantNetService("test-only")
    with patch("src.ai.vision.plantnet.requests.post", return_value=response) as post:
        assert PlantNetService("").identify([image]).status == "not_configured"
        assert service.identify([image]).status == "quota_exhausted"
        assert service.identify([image]).status == "quota_exhausted"
    assert post.call_count == 1


@pytest.mark.parametrize("code", [429, 503, 404, None])
def test_gemini_primary_failure_uses_fallback_once(code):
    failure = RuntimeError()
    failure.code = code
    call = MagicMock(side_effect=[failure, "fallback response", "later response"])
    policy = ModelFailover(("primary", "lite"))
    assert policy.run(call) == ("fallback response", "lite")
    assert [item.args[0] for item in call.call_args_list] == ["primary", "lite"]
    if code is not None:
        assert policy.run(call) == ("later response", "lite")


def test_gemini_exhausted():
    failure = RuntimeError()
    failure.code = 429
    call = MagicMock(side_effect=failure)
    policy = ModelFailover(("primary", "lite"))
    for _ in range(2):
        with pytest.raises(GeminiUnavailable):
            policy.run(call)
    assert call.call_count == 2


@pytest.mark.parametrize("scientific,comparison", [
    ("Azadirachta indica A.Juss.", "agreement"),
    ("Citrus sinensis", "disagreement"),
])
def test_reconcile_species(scientific, comparison):
    vision = VisionAssessment(is_plant_image=True, is_leaf=True, scientific_name=scientific,
                              identification_certainty="high")
    plantnet = PlantNetEvidence(status="available", candidates=[
        IdentificationCandidate(scientific_name="Azadirachta indica", score=0.85),
    ])
    identity = reconcile(vision, plantnet)
    assert identity.comparison == comparison
    assert identity.contributors == ["Gemini", "Pl@ntNet"]


def test_access_control_and_size_limit(monkeypatch):
    monkeypatch.setenv("PLANT_DOCTOR_ACCESS_MODE", "password")
    monkeypatch.setenv("PLANT_DOCTOR_ACCESS_PASSWORD", "mock-password-for-tests-only")
    app = FastAPI()
    app.add_middleware(RequestGuard)

    @app.post("/chat")
    def chat():
        return {"ok": True}

    with TestClient(app) as client:
        assert client.post("/chat", json={}).status_code == 401
        assert client.post("/chat", json={}, auth=("plantdoctor", "wrong")).status_code == 401
        assert client.post("/chat", json={}, auth=("plantdoctor", "mock-password-for-tests-only")).headers["Cache-Control"] == "no-store"
        assert client.post("/chat", content=b"a" * 65537, auth=("plantdoctor", "mock-password-for-tests-only")).status_code == 413


def test_concurrency_caps_and_keeps_context_isolated():
    async def run():
        entered, release = asyncio.Event(), asyncio.Event()
        calls = []

        async def downstream(scope, receive, send):
            calls.append(scope["client"][0])
            if len(calls) == 2:
                entered.set()
            await release.wait()
            await send({"type": "http.response.start", "status": 200, "headers": []})
            await send({"type": "http.response.body", "body": scope["client"][0].encode()})

        guard = RequestGuard(downstream)
        guard.credential = None

        async def request(user):
            messages = []

            async def send(message):
                messages.append(message)

            await guard({"type": "http", "path": "/chat", "method": "POST",
                         "headers": [(b"content-length", b"2")], "client": (user, 1)}, None, send)
            return messages

        first, second = asyncio.create_task(request("neem")), asyncio.create_task(request("tomato"))
        await entered.wait()
        third = asyncio.create_task(request("third"))
        await asyncio.sleep(0)
        assert calls == ["neem", "tomato"]
        assert (await request("fourth"))[0]["status"] == 503
        release.set()
        assert (await first)[1]["body"] == b"neem"
        assert (await second)[1]["body"] == b"tomato"
        assert (await third)[1]["body"] == b"third"

    asyncio.run(run())


def test_daily_quota_isolates_visitors_and_caps_total(monkeypatch, tmp_path):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.setenv("PLANT_DOCTOR_ACCESS_MODE", "anonymous")
    monkeypatch.setenv("PLANT_DOCTOR_DAILY_USER_LIMIT", "2")
    monkeypatch.setenv("PLANT_DOCTOR_DAILY_GLOBAL_LIMIT", "3")
    app = FastAPI()
    app.add_middleware(RequestGuard)

    @app.post("/chat")
    def chat():
        return {"ok": True}

    first, second, third = (TestClient(app) for _ in range(3))
    with first, second, third:
        assert [first.post("/chat", json={}).status_code for _ in range(3)] == [200, 200, 429]
        assert second.post("/chat", json={}).status_code == 200
        assert third.post("/chat", json={}).status_code == 429


def test_short_window_cap_is_shared_across_origin_clients():
    from fastapi import Request
    from src.api.rate_limit import SlidingWindowRateLimiter

    app = FastAPI()
    limiter = SlidingWindowRateLimiter(max_requests=20)

    @app.post("/predict")
    def predict(request: Request):
        limiter.check(request)
        return {"ok": True}

    with TestClient(app) as client:
        results = [client.post("/predict", headers={"Cookie": f"plant_visitor={i:032x}"}).status_code
                   for i in range(21)]
    assert results == [200] * 20 + [429]


@pytest.mark.skipif(os.name != "nt", reason="Windows launcher")
def test_named_configuration_refuses_temporary_or_unprotected_host(monkeypatch, tmp_path):
    from scripts.plant_doctor_launcher import configuration

    conf, exe = tmp_path / "tunnel.yml", tmp_path / "cloudflared.exe"
    conf.touch()
    exe.touch()
    monkeypatch.setenv("PLANT_DOCTOR_CLOUDFLARED", str(exe))
    monkeypatch.setenv("PLANT_DOCTOR_TUNNEL_CONFIG", str(conf))
    monkeypatch.setenv("PLANT_DOCTOR_HOSTNAME", "plant.example.org")
    monkeypatch.setenv("PLANT_DOCTOR_ACCESS_MODE", "password")
    monkeypatch.delenv("PLANT_DOCTOR_ACCESS_PASSWORD", raising=False)
    with pytest.raises(ValueError):
        configuration("named")
    monkeypatch.setenv("PLANT_DOCTOR_ACCESS_PASSWORD", "x" * 24)
    assert configuration("named")[1] == "https://plant.example.org"
    monkeypatch.setenv("PLANT_DOCTOR_HOSTNAME", "plant.cfargotunnel.com")
    with pytest.raises(ValueError):
        configuration("named")



@pytest.mark.skipif(os.name != "nt", reason="Windows launcher")
def test_supervisor_restarts_named_tunnel_after_process_failure(monkeypatch, tmp_path):
    from contextlib import nullcontext
    from pathlib import Path
    from scripts import plant_doctor_launcher as launcher

    monkeypatch.setattr(launcher, "RUN", tmp_path)
    monkeypatch.setattr(launcher, "STOP", tmp_path / "stop")
    monkeypatch.setattr(launcher, "STATE", tmp_path / "status.json")
    monkeypatch.setattr(launcher, "child_job", lambda: nullcontext(lambda process: None))
    monkeypatch.setattr(launcher, "busy_port", lambda _port: False)
    monkeypatch.setattr(launcher, "configuration", lambda mode: (
        "named", "https://plant.example.org", Path("mock.yml"), Path("cloudflared.exe"), ("plantdoctor", "test"),
    ))
    monkeypatch.setattr(launcher, "health", lambda *_args, **_kwargs: True)
    monkeypatch.setattr(launcher, "protected_site", lambda *_args: True)
    now = [0.0]
    monkeypatch.setattr(launcher.time, "monotonic", lambda: now[0])

    def advance(seconds):
        now[0] += seconds
        if now[0] >= 14:
            launcher.STOP.touch()

    monkeypatch.setattr(launcher.time, "sleep", advance)
    origin = MagicMock(pid=100, **{"poll.return_value": None})
    first = MagicMock(pid=101)
    first.poll.side_effect = lambda: 1 if now[0] >= 6 else None
    second = MagicMock(pid=102, **{"poll.return_value": None})
    spawn = MagicMock(side_effect=[origin, first, second])
    monkeypatch.setattr(launcher, "launch", spawn)
    launcher.supervise("named")
    assert [call.args[1] for call in spawn.call_args_list] == ["origin", "tunnel", "tunnel"]
    assert spawn.call_args_list[-1].args[0][-3:] == ["--config", "mock.yml", "run"]
    assert launcher.status()["stopped"] is True


def test_separate_chat_clients_send_only_their_own_context():
    from src.api import main

    service = MagicMock()
    service.reply_with_model.side_effect = lambda message, context, history: (
        f"{context['plant']}:{len(history)}", "test",
    )
    main.chat_limiter._hits.clear()
    with patch.object(main, "gemini_chat", service), TestClient(main.app) as first, TestClient(main.app) as second:
        one = first.post("/chat", json={"message": "Help", "plant_context": {"plant": "Neem"},
                                       "history": [{"role": "user", "content": "Earlier"}]})
        two = second.post("/chat", json={"message": "Help", "plant_context": {"plant": "Potato"}})
        assert one.json()["reply"] == "Neem:1"
        assert two.json()["reply"] == "Potato:0"



def test_conflicting_specialized_evidence_blocks_crop_prediction():
    import io
    from PIL import ImageDraw
    from src.api import main

    photo = Image.new("RGB", (300, 300), "#dedede")
    ImageDraw.Draw(photo).ellipse((30, 50, 260, 250), fill="#207732")
    buffer = io.BytesIO()
    photo.save(buffer, "JPEG")
    visual = VisionAssessment(
        is_plant_image=True, is_leaf=True, common_name="Orange", scientific_name="Citrus sinensis",
        identification_certainty="high", overall_health="Appears healthy",
    )
    plantnet = PlantNetEvidence(status="available", candidates=[
        IdentificationCandidate(scientific_name="Azadirachta indica", score=0.9, common_names=["Neem"]),
    ])
    main.predict_limiter._hits.clear()
    with (
        patch.object(main, "gemini_vision", MagicMock(analyze=MagicMock(return_value=visual))),
        patch.object(main.plantnet_service, "identify", return_value=plantnet),
        patch.object(main.predictor, "predict") as classify,
    ):
        with TestClient(main.app) as client:
            response = client.post("/predict", files={"file": ("leaf.jpg", buffer.getvalue(), "image/jpeg")})
    assert response.status_code == 200
    data = response.json()
    assert data["report"]["plant_identification"]["comparison"] == "disagreement"
    assert data["report"]["identification_certainty"] == "uncertain"
    assert data["hybrid_decision"]["conflict_detected"] is True
    assert data["predicted_class"] is None
    classify.assert_not_called()


def test_wrong_method_does_not_consume_analysis_quota(monkeypatch, tmp_path):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.setenv("PLANT_DOCTOR_ACCESS_MODE", "anonymous")
    monkeypatch.setenv("PLANT_DOCTOR_DAILY_GLOBAL_LIMIT", "1")
    app = FastAPI()
    app.add_middleware(RequestGuard)

    @app.post("/predict")
    def predict():
        return {"ok": True}

    with TestClient(app) as client:
        assert client.get("/predict").status_code == 405
        assert client.post("/predict", json={}).status_code == 200
        assert client.post("/predict", json={}).status_code == 429
