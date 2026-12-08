"""Benchmark local HTTP analysis with fixed provider delays or opt-in live calls."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import socket
import statistics
import sys
import tempfile
from threading import Thread
import time

import ctypes
from ctypes import wintypes
import requests
import uvicorn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def peak_working_set():
    # PROCESS_MEMORY_COUNTERS for this Windows laptop.
    class Counters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD),
                    ("peak", ctypes.c_size_t), ("rest", ctypes.c_size_t * 7)]
    counters = Counters()
    counters.cb = ctypes.sizeof(counters)
    kernel = ctypes.windll.kernel32
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    query = ctypes.windll.psapi.GetProcessMemoryInfo
    query.argtypes = (wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD)
    if not query(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
        raise ctypes.WinError()
    return counters.peak


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--live", action="store_true", help="Uses configured provider quotas")
    parser.add_argument("--rounds", type=int, default=6)
    args = parser.parse_args()
    payload = args.image.read_bytes()
    with tempfile.TemporaryDirectory() as local:
        os.environ["LOCALAPPDATA"] = local
        os.environ["PLANT_DOCTOR_ACCESS_MODE"] = "anonymous"
        # Isolate benchmark quota from visitor traffic.
        os.environ["PLANT_DOCTOR_DAILY_GLOBAL_LIMIT"] = "10000"
        os.environ["PLANT_DOCTOR_DAILY_USER_LIMIT"] = "10000"
        run(args, payload)


def run(args, payload):
    from src.api import main
    from src.api.schemas import PlantNetEvidence, VisionAssessment, WeatherData

    stages = defaultdict(list)
    calls = Counter()

    def wrap(target, name, stage, fixture=None, delay=0):
        original = getattr(target, name)
        def measure(*a, **kw):
            started = time.perf_counter()
            try:
                if fixture is None or args.live:
                    return original(*a, **kw)
                time.sleep(delay)
                return fixture.model_copy(deep=True)
            finally:
                stages[stage].append(time.perf_counter() - started)
        setattr(target, name, measure)

    vision = VisionAssessment(is_plant_image=True, is_leaf=True, image_quality="good",
                              common_name="Tomato", scientific_name="Solanum lycopersicum",
                              identification_certainty="high", overall_health="Appears healthy",
                              severity="none", uncertainty="Single photograph.", assessment="Healthy-appearing tomato leaf.")
    if main.gemini_vision is None:
        if args.live:
            raise RuntimeError("Live benchmark requires configured Gemini")
        from types import SimpleNamespace
        main.gemini_vision = SimpleNamespace(analyze=lambda image: vision)
    wrap(main, "validate_and_load_image", "validation")
    wrap(main.gemini_vision, "analyze", "gemini", vision, 1.2)
    wrap(main.plantnet_service, "identify", "plantnet", PlantNetEvidence(status="no_match"), .4)
    wrap(main.weather_service, "fetch_weather", "weather", WeatherData(status="skipped"), .6)
    wrap(main.predictor, "predict", "mobilenet")
    wrap(main, "reconcile", "reconcile")
    wrap(main, "route_analysis", "hybrid")
    wrap(main, "build_unified_report", "report")

    if args.live:
        if not main.plantnet_service.key:
            raise RuntimeError("Live benchmark requires configured PlantNet")
        from google.genai.models import Models
        original_generate = Models.generate_content
        def generate(self, *a, **kw):
            calls["gemini"] += 1
            return original_generate(self, *a, **kw)
        Models.generate_content = generate
        original_send = requests.Session.send
        def send(self, request, **kw):
            for host, provider in (("my-api.plantnet.org", "plantnet"), ("api.open-meteo.com", "weather")):
                if request.url.startswith("https://" + host + "/"):
                    calls[provider] += 1
            return original_send(self, request, **kw)
        requests.Session.send = send

    def stats(samples):
        return {"median_ms": round(statistics.median(samples)*1000, 2),
                "p95_ms": round(sorted(samples)[math.ceil(.95*len(samples))-1]*1000, 2), "n": len(samples)}

    async def timed_app(scope, receive, send):
        if scope["type"] != "http" or scope["path"] != "/predict":
            return await main.app(scope, receive, send)
        started = time.perf_counter()

        async def timed_receive():
            message = await receive()
            if message["type"] == "http.request" and not message.get("more_body", False):
                stages["upload_receive"].append(time.perf_counter() - started)
            return message

        await main.app(scope, timed_receive, send)

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        url = f"http://127.0.0.1:{sock.getsockname()[1]}"
        server = uvicorn.Server(uvicorn.Config(timed_app, log_level="error"))
        thread = Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        try:
            while not server.started and thread.is_alive():
                time.sleep(.02)
            if not server.started:
                raise RuntimeError("Benchmark server failed to start")

            def request(_):
                started = time.perf_counter()
                response = requests.post(url+"/predict", files={"file": (args.image.name, payload)},
                                         data={"latitude": "12.97", "longitude": "77.59",
                                               "growing_environment": "outdoor"}, timeout=90)
                elapsed = time.perf_counter()-started
                response.raise_for_status()
                result = response.json()
                return elapsed, (result["predicted_class"], result["hybrid_decision"]["routing_mode"],
                                 result["report"]["overall_health_assessment"], result["gemini_status"])

            for users in (1, 3):
                stages.clear()
                calls.clear()
                cpu = time.process_time()
                start = time.perf_counter()
                results = []
                with ThreadPoolExecutor(users) as pool:
                    for _ in range(args.rounds):
                        results.extend(pool.map(request, range(users)))
                print(json.dumps({"users": users, "mode": "live" if args.live else "controlled",
                                  "latency": stats([t for t, _ in results]),
                                  "stages": {name: stats(times) for name, times in stages.items()},
                                  "provider_calls": {k:calls[k] for k in ("gemini","plantnet","weather")} if args.live else {k:len(stages[k]) for k in ("gemini","plantnet","weather")},
                                  "cpu_pct_one_core": round(100*(time.process_time()-cpu)/(time.perf_counter()-start), 1),
                                  "peak_rss_mib": round(peak_working_set()/2**20, 1),
                                  "diagnostics": sorted(set(str(value) for _, value in results))}), flush=True)
        finally:
            server.should_exit = True
            thread.join(timeout=10)


if __name__ == "__main__":
    main()
