"""Manage only child processes launched by this Windows supervisor."""
import argparse
from contextlib import contextmanager
import ctypes
from ctypes import wintypes
import hashlib
import importlib.util
import json
import msvcrt
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys
import time
import webbrowser

import requests
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
PROJECT_ID = hashlib.sha256(str(ROOT).casefold().encode()).hexdigest()[:12]
RUN = Path(os.environ["LOCALAPPDATA"]) / "AI-Plant-Doctor" / PROJECT_ID
STATE, STOP = RUN / "status.json", RUN / "stop"
ORIGIN = "http://127.0.0.1:8000"
load_dotenv(ROOT / ".env")


def tailscale_cli():
    candidate = Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Tailscale" / "tailscale.exe"
    return shutil.which("tailscale.exe") or (str(candidate) if candidate.is_file() else None)


def tailscale_status():
    exe = tailscale_cli()
    if not exe:
        return {"state": "CLI unavailable"}
    try:
        data = json.loads(subprocess.check_output(
            [exe, "status", "--json"], timeout=5, creationflags=subprocess.CREATE_NO_WINDOW,
        ))
    except (OSError, ValueError, subprocess.SubprocessError):
        return {"state": "CLI unavailable or service unreachable"}
    name = (data.get("Self") or {}).get("DNSName", "").rstrip(".").lower()
    return {
        "state": data.get("BackendState"),
        "magic_dns": (data.get("CurrentTailnet") or {}).get("MagicDNSEnabled"),
        "https_enabled": name in (data.get("CertDomains") or []),
        "url": f"https://{name}" if re.fullmatch(r"(?:[a-z0-9-]+\.)+ts\.net", name) else "",
    }


def funnel_port_available(exe):
    # Port 443 is shared by private Serve and public Funnel. Foreground mode
    # automatically removes its session when our Windows job closes.
    data = json.loads(subprocess.check_output(
        [exe, "serve", "status", "--json"], timeout=5, creationflags=subprocess.CREATE_NO_WINDOW,
    ))

    def uses_port(config):
        return (
            "443" in config.get("TCP", {})
            or any(host.endswith(":443") for host in config.get("Web", {}))
            or any(uses_port(session) for session in config.get("Foreground", {}).values())
        )

    return not uses_port(data)


class BasicLimits(ctypes.Structure):
    _fields_ = [("process_time", ctypes.c_longlong), ("job_time", ctypes.c_longlong),
                ("flags", wintypes.DWORD), ("min_ram", ctypes.c_size_t), ("max_ram", ctypes.c_size_t),
                ("active", wintypes.DWORD), ("affinity", ctypes.c_size_t),
                ("priority", wintypes.DWORD), ("schedule", wintypes.DWORD)]


class JobLimits(ctypes.Structure):
    _fields_ = [("basic", BasicLimits), ("io", ctypes.c_ulonglong * 6), ("memory", ctypes.c_size_t * 4)]


@contextmanager
def child_job():
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateJobObjectW.restype = wintypes.HANDLE
    kernel.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    kernel.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    resume = ctypes.WinDLL("ntdll").NtResumeProcess
    resume.argtypes = [wintypes.HANDLE]
    resume.restype = ctypes.c_long
    job = kernel.CreateJobObjectW(None, None)
    if not job:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        limits = JobLimits()
        limits.basic.flags = 0x2000  # Kill managed children when the job handle closes.
        if not kernel.SetInformationJobObject(job, 9, ctypes.byref(limits), ctypes.sizeof(limits)):
            raise ctypes.WinError(ctypes.get_last_error())

        def attach(process):
            handle = int(process._handle)
            if not kernel.AssignProcessToJobObject(job, handle):
                error = ctypes.get_last_error()
                process.terminate()
                raise ctypes.WinError(error)
            if resume(handle) != 0:
                process.terminate()
                raise OSError("Unable to resume managed process.")

        yield attach
    finally:
        kernel.CloseHandle(job)


@contextmanager
def claim():
    RUN.mkdir(parents=True, exist_ok=True)
    with (RUN / "launcher.lock").open("a+b") as lock:
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            yield False
            return
        try:
            yield True
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)


def save(**values):
    temp = STATE.with_suffix(".tmp")
    temp.write_text(json.dumps(values), encoding="utf-8")
    for attempt in range(5):
        try:
            temp.replace(STATE)
            return
        except PermissionError:
            if attempt == 4:
                raise
            time.sleep(0.05 * (attempt + 1))


def status():
    try:
        return json.loads(STATE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def funnel_approval_url():
    try:
        output = (RUN / "tunnel.log").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    if "Funnel is not enabled on your tailnet" not in output or "Available on the internet" in output:
        return None
    match = re.search(r"https://login\.tailscale\.com/[^\s<>]+", output)
    return match[0] if match else None


def configuration(mode):
    password = os.getenv("PLANT_DOCTOR_ACCESS_PASSWORD", "")
    host = os.getenv("PLANT_DOCTOR_HOSTNAME", "").strip().lower()
    config = Path(os.path.expandvars(os.getenv("PLANT_DOCTOR_TUNNEL_CONFIG", "~/.cloudflared/plant-doctor.yml"))).expanduser()
    exe = Path(os.getenv("PLANT_DOCTOR_CLOUDFLARED", r"C:\Program Files (x86)\cloudflared\cloudflared.exe"))
    if mode == "auto":
        mode = "funnel"
    access = os.getenv("PLANT_DOCTOR_ACCESS_MODE", "anonymous").strip().lower()
    if access not in ("anonymous", "password"):
        raise ValueError("Access mode must be anonymous or password.")
    if access == "anonymous":
        password = ""
    if access == "password" and (len(password) < 24 or not password.isascii()):
        raise ValueError("Public mode requires an ASCII access password of at least 24 characters.")
    if mode in ("quick", "named") and not exe.is_file():
        raise ValueError("Cloudflare fallback requires cloudflared.")
    if mode == "funnel":
        info = tailscale_status()
        if info["state"] != "Running" or not info.get("magic_dns") or not info.get("url"):
            raise ValueError("Funnel requires connected Tailscale and a MagicDNS hostname.")
        return mode, info["url"], config, tailscale_cli(), ("plantdoctor", password) if password else None
    if mode == "named" and (
        not re.fullmatch(r"(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,63}", host)
        or host.endswith((".trycloudflare.com", ".cfargotunnel.com")) or not config.is_file()
    ):
        raise ValueError("Named mode requires a real public hostname and an existing tunnel configuration.")
    return mode, (f"https://{host}" if mode == "named" else ""), config, exe, ("plantdoctor", password) if password else None


def health(url, auth, public=False):
    try:
        with requests.Session() as session:
            session.trust_env = False
            if public and auth:
                check = session.get(url + "/health", timeout=3, allow_redirects=False)
                if check.status_code != 401 or "AI Plant Doctor" not in check.headers.get("WWW-Authenticate", ""):
                    return False
            result = session.get(url + "/health", auth=auth, timeout=3, allow_redirects=False)
            return (result.status_code == 200 and result.json().get("application") == "AI Plant Doctor"
                    and result.json().get("model_loaded") is True)
    except (requests.RequestException, ValueError, AttributeError):
        return False


def protected_site(url, auth):
    try:
        with requests.Session() as session:
            session.trust_env = False
            for method, path in (("GET", "/"), ("POST", "/predict"), ("POST", "/chat"), ("GET", "/weather")) if auth else ():
                response = session.request(method, url + path, timeout=3, allow_redirects=False)
                if response.status_code != 401 or "AI Plant Doctor" not in response.headers.get("WWW-Authenticate", ""):
                    return False
            home = session.get(url + "/", auth=auth, timeout=3, allow_redirects=False)
            if home.status_code != 200 or "text/html" not in home.headers.get("Content-Type", ""):
                return False
            return all(session.get(url + path, auth=auth, timeout=3, allow_redirects=False).status_code == 404
                       for path in ("/docs", "/redoc", "/openapi.json", "/.env", "/admin", "/stop_plant_doctor.bat"))
    except requests.RequestException:
        return False


def busy_port():
    with socket.socket() as sock:
        sock.settimeout(0.5)
        return sock.connect_ex(("127.0.0.1", 8000)) == 0


def launch(command, name, attach, public=False):
    env = os.environ.copy()
    if name == "tunnel":
        env = {k: v for k, v in env.items() if not k.startswith(("GEMINI_", "PLANTNET_", "PLANT_DOCTOR_"))}
    else:
        env.setdefault("OMP_NUM_THREADS", "2")
        env.setdefault("MKL_NUM_THREADS", "2")
        env["PLANT_DOCTOR_PUBLIC_LAUNCH"] = "1" if public else "0"
    path = RUN / (name + ".log")
    if path.exists():
        path.replace(path.with_suffix(".previous.log"))
    with path.open("wb") as output:
        process = subprocess.Popen(command, cwd=ROOT, stdout=output, stderr=subprocess.STDOUT,
                                   stdin=subprocess.DEVNULL, creationflags=subprocess.CREATE_NO_WINDOW | 0x00000004, env=env)
        attach(process)
    return process


def supervise(mode):
    with claim() as owned:
        if not owned:
            return
        STOP.unlink(missing_ok=True)
        try:
            mode, url, config, exe, auth = configuration(mode)
            if busy_port():
                raise ValueError("Port 8000 is occupied. The existing process was left alone.")
            with child_job() as attach:
                origin = tunnel = None
                origin_retry = tunnel_retry = 0
                origin_delay = tunnel_delay = 2
                healthy_at = 0
                public_checked = 0
                public_ready = False
                while not STOP.exists():
                    now = time.monotonic()
                    if origin and origin.poll() is not None:
                        if tunnel and tunnel.poll() is None:
                            tunnel.terminate()
                            tunnel.wait(timeout=5)
                        origin, origin_retry = None, now + origin_delay
                        origin_delay = min(origin_delay * 2, 60)
                    if origin is None and now >= origin_retry:
                        if busy_port():
                            raise ValueError("Another process occupies port 8000.")
                        origin = launch([sys.executable, "-m", "uvicorn", "src.api.main:app", "--host",
                                         "127.0.0.1", "--port", "8000", "--no-access-log", "--no-proxy-headers"],
                                        "origin", attach, public=mode != "local")
                        healthy_at = now
                    ready = bool(origin and health(ORIGIN, auth))
                    if ready:
                        healthy_at = now
                    elif origin and origin.poll() is None and now - healthy_at > 120:
                        raise ValueError("FastAPI failed its health check. See origin.log.")
                    if tunnel and tunnel.poll() is not None:
                        tunnel, tunnel_retry = None, now + tunnel_delay
                        tunnel_delay = min(tunnel_delay * 2, 60)
                        public_checked = 0
                        public_ready = False
                        if mode == "quick":
                            url = ""
                    if ready and tunnel is None and mode != "local" and now >= tunnel_retry:
                        if not health(ORIGIN, auth, public=True) or not protected_site(ORIGIN, auth):
                            raise ValueError("Public startup blocked: origin access protection check failed.")
                        if mode == "funnel":
                            if not funnel_port_available(exe):
                                raise ValueError("Tailscale port 443 is already configured. Existing services were left alone.")
                            command = [str(exe), "funnel", "--https=443", ORIGIN]
                        else:
                            command = [str(exe), "tunnel", "--no-autoupdate"]
                            command += ["--config", str(config), "run"] if mode == "named" else ["--url", ORIGIN]
                        tunnel = launch(command, "tunnel", attach)
                    if tunnel and mode == "quick" and not url:
                        output = (RUN / "tunnel.log").read_text(encoding="utf-8", errors="replace")
                        match = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", output)
                        if match:
                            url = match[0]
                    if ready and tunnel and url and now >= public_checked:
                        public_ready = health(url, auth, public=True) and (
                            public_ready or protected_site(url, auth)
                        )
                        public_checked = now + (20 if public_ready else 4)
                    verified = bool(ready and tunnel and tunnel.poll() is None and public_ready)
                    save(managed=True, mode=mode, local_healthy=ready, public_verified=verified,
                         tunnel_running=bool(tunnel and tunnel.poll() is None), url=url or ORIGIN,
                         origin_pid=origin.pid if origin else None, tunnel_pid=tunnel.pid if tunnel else None)
                    for _ in range(8):
                        if STOP.exists():
                            break
                        time.sleep(0.25)
            save(managed=False, stopped=True)
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            save(managed=False, error=str(error))
            return 1
        finally:
            STOP.unlink(missing_ok=True)


def start(mode, browser):
    mode, _, _, _, auth = configuration(mode)
    for module in ("uvicorn", "fastapi", "torch", "google.genai", "PIL", "multipart"):
        if importlib.util.find_spec(module) is None:
            raise ValueError(f"Missing package {module}. Install requirements.txt in the existing .venv.")
    if not (ROOT / "models/leaf_disease/best.pt").is_file():
        raise ValueError("The trained checkpoint is missing.")
    with claim() as available:
        if available and time.time() - status().get("starting", 0) > 10:
            if busy_port():
                if mode == "local" and health(ORIGIN, auth):
                    print(f"AI Plant Doctor is already running outside the launcher at {ORIGIN}.")
                    if browser:
                        webbrowser.open(ORIGIN)
                    return 0
                raise ValueError("Port 8000 is occupied by an unmanaged process.")
            save(managed=True, mode=mode, starting=time.time())
            with (RUN / "supervisor.log").open("ab") as log:
                subprocess.Popen([sys.executable, __file__, "supervise", "--mode", mode],
                                 cwd=ROOT, creationflags=subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP,
                                 stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
    deadline = time.monotonic() + 135
    while time.monotonic() < deadline:
        current = status()
        if current.get("mode") and current["mode"] != mode:
            raise ValueError("A different launch mode is running. Stop it before switching modes.")
        if current.get("error"):
            raise ValueError(current["error"])
        if current.get("public_verified") or (current.get("mode") == "local" and current.get("local_healthy")):
            label = "Temporary Quick Tunnel" if current["mode"] == "quick" else "AI Plant Doctor"
            print(f'{label} is ready. Open {current["url"]} on your phone or laptop.')
            if browser:
                webbrowser.open(current["url"])
            return 0
        if mode == "funnel" and current.get("tunnel_running"):
            approval = funnel_approval_url()
            if approval:
                print("Approve Funnel in the Tailscale browser page, then run Start again.")
                print(approval)
                if browser:
                    webbrowser.open(approval)
                return 1
        time.sleep(1)
    current = status()
    if current.get("local_healthy"):
        print(f"Origin healthy at {ORIGIN}. Public HTTPS is still unverified. See launcher logs in {RUN}.")
        if browser:
            webbrowser.open(ORIGIN)
    else:
        print(f"Origin is not ready. See launcher logs in {RUN}.")
    return 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("start", "stop", "status", "supervise"))
    parser.add_argument("--mode", choices=("auto", "funnel", "local", "named", "quick"), default="auto")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--open-browser", action="store_true", help="Open the verified website on this laptop.")
    group.add_argument("--no-browser", dest="open_browser", action="store_false")
    parser.set_defaults(open_browser=False)
    args = parser.parse_args()
    if args.action == "supervise":
        return supervise(args.mode)
    elif args.action == "start":
        return start(args.mode, args.open_browser)
    elif args.action == "status":
        print(f"Logs: {RUN}")
        print("Tailscale:", json.dumps(tailscale_status()))
        if exe := tailscale_cli():
            print("Funnel:", flush=True)
            subprocess.run([exe, "funnel", "status"], timeout=5, check=False)
        with claim() as available:
            current = status()
            if (not available and current.get("mode") == "funnel" and current.get("tunnel_running")
                    and not current.get("public_verified") and funnel_approval_url()):
                current["funnel_approval_pending"] = True
            print(json.dumps({"managed": False, "last_status": current} if available else current, indent=2))
    else:
        with claim() as available:
            if available:
                print("No managed process is running.")
                return 0
            STOP.touch()
        for _ in range(70):
            time.sleep(0.5)
            with claim() as available:
                if available:
                    print("Managed services stopped.")
                    return 0
        raise ValueError("Shutdown is still pending. Inspect launcher status and logs.")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        print(error, file=sys.stderr)
        sys.exit(1)
