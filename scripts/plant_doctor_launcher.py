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
FUNNEL_ORIGIN = "http://127.0.0.1:18743"
FUNNEL_OWNER = RUN / "funnel-owner.txt"
FUNNEL_URL = RUN / "funnel-url.txt"
load_dotenv(ROOT / ".env")


def tailscale_cli():
    candidate = Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Tailscale" / "tailscale.exe"
    return shutil.which("tailscale.exe") or (str(candidate) if candidate.is_file() else None)


def run_tailscale(exe, *args):
    # The Tailscale subprocess needs neither provider credentials nor app settings.
    env = {key: value for key, value in os.environ.items()
           if not key.upper().startswith(("GEMINI_", "GOOGLE_API_KEY", "PLANTNET_", "PLANT_DOCTOR_"))}
    return subprocess.run(
        [exe, *args], stdin=subprocess.DEVNULL, capture_output=True, text=True,
        encoding="utf-8", errors="replace", timeout=5, check=True,
        creationflags=subprocess.CREATE_NO_WINDOW, env=env,
    ).stdout


def tailscale_status(exe):
    if not exe:
        return {"state": "CLI unavailable"}
    try:
        data = json.loads(run_tailscale(exe, "status", "--json"))
    except (OSError, ValueError, subprocess.SubprocessError):
        return {"state": "CLI or service unreachable"}
    name = (data.get("Self") or {}).get("DNSName", "").rstrip(".").lower()
    return {
        "state": data.get("BackendState") or "unknown",
        "magic_dns": (data.get("CurrentTailnet") or {}).get("MagicDNSEnabled"),
        "url": f"https://{name}" if re.fullmatch(r"(?:[a-z0-9-]+\.)+ts\.net", name) else "",
    }


def read_url(path):
    try:
        value = path.read_text(encoding="ascii").strip()
    except FileNotFoundError:
        return ""
    if not re.fullmatch(r"https://(?:[a-z0-9-]+\.)+ts\.net", value):
        raise ValueError(f"Invalid saved Tailscale URL in {path.name}.")
    return value


def save_url(path, url):
    temp = path.with_suffix(".tmp")
    temp.write_text(url, encoding="ascii")
    temp.replace(path)


def serve_config(exe):
    return json.loads(run_tailscale(exe, "serve", "status", "--json"))


def port_in_use(config):
    return (
        "443" in (config.get("TCP") or {})
        or any(host.endswith(":443") for host in (config.get("Web") or {}))
        or any(host.endswith(":443") and allowed for host, allowed in (config.get("AllowFunnel") or {}).items())
        or any(port_in_use(session) for session in (config.get("Foreground") or {}).values())
    )


def funnel_target(config, url):
    host = url.removeprefix("https://") + ":443"
    handlers = ((config.get("Web") or {}).get(host) or {}).get("Handlers") or {}
    return (handlers.get("/") or {}).get("Proxy", "").rstrip("/")


def funnel_status(config, url):
    host = url.removeprefix("https://") + ":443"
    if funnel_target(config, url) == FUNNEL_ORIGIN and (config.get("AllowFunnel") or {}).get(host):
        return "configured"
    return "port 443 in use" if port_in_use(config) else "missing"


def funnel_failure(error):
    if isinstance(error, subprocess.CalledProcessError):
        output = ((error.stdout or "") + (error.stderr or "")).lower()
        if "login.tailscale.com/" in output:
            return "Tailscale requires Funnel or HTTPS approval. See the Windows deployment guide."
        if "access is denied" in output or "access denied" in output or "permission" in output:
            return "Tailscale denied permission to manage Funnel."
    return "Tailscale could not apply or read the Funnel configuration."


def ensure_funnel(exe, url):
    config = serve_config(exe)
    state = funnel_status(config, url)
    owner = read_url(FUNNEL_OWNER)
    if owner and owner != url:
        raise ValueError("The recorded Funnel belongs to a different hostname.")
    if state == "configured" and owner == url:
        return
    if state != "missing":
        raise ValueError("Tailscale port 443 is already configured. Existing services were left alone.")
    # Record intent before changing Tailscale so Stop can recover from an interrupted CLI call.
    if not owner:
        save_url(FUNNEL_OWNER, url)
    run_tailscale(exe, "funnel", "--bg", "--https=443", FUNNEL_ORIGIN)
    if funnel_status(serve_config(exe), url) != "configured":
        raise ValueError("Tailscale did not confirm the public route. Check Funnel permissions.")


def remove_funnel():
    url = read_url(FUNNEL_OWNER)
    if not url:
        return
    exe = tailscale_cli()
    if not exe:
        raise ValueError("Funnel cleanup is pending. Reinstall or reconnect Tailscale and run Stop again.")
    try:
        # While Tailscale is down it can return an empty config for the active profile.
        info = tailscale_status(exe)
        if info["state"] != "Running" or info.get("url") != url:
            raise ValueError("Funnel cleanup is pending. Connect Tailscale on the original hostname and run Stop again.")
        config = serve_config(exe)
        if funnel_target(config, url) == FUNNEL_ORIGIN:
            run_tailscale(exe, "funnel", "--bg", "--https=443", FUNNEL_ORIGIN, "off")
            if funnel_target(serve_config(exe), url) == FUNNEL_ORIGIN:
                raise ValueError("Funnel cleanup is pending. Run Stop again.")
    except (OSError, subprocess.SubprocessError) as error:
        raise ValueError("Funnel cleanup is pending. " + funnel_failure(error) + " Run Stop again.") from None
    FUNNEL_OWNER.unlink(missing_ok=True)


def internet_status():
    try:
        with requests.Session() as session:
            session.trust_env = False
            result = session.get("https://www.gstatic.com/generate_204", timeout=3, allow_redirects=False)
            return "reachable" if result.status_code == 204 else "probe returned an unexpected response"
    except requests.RequestException:
        return "HTTPS probe unreachable"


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
def claim(name="launcher", *, wait=False):
    RUN.mkdir(parents=True, exist_ok=True)
    with (RUN / (name + ".lock")).open("a+b") as lock:
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK if wait else msvcrt.LK_NBLCK, 1)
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


@contextmanager
def control():
    deadline = time.monotonic() + 50
    while time.monotonic() < deadline:
        with claim("controls") as available:
            if available:
                yield
                return
        time.sleep(0.2)
    raise ValueError("Another Start or Stop operation is still in progress.")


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
    if mode in ("quick", "named") and access != "password":
        raise ValueError("Cloudflare fallback requires password access mode.")
    if access == "anonymous":
        password = ""
    if access == "password" and (len(password) < 24 or not password.isascii()):
        raise ValueError("Public mode requires an ASCII access password of at least 24 characters.")
    if mode in ("quick", "named") and not exe.is_file():
        raise ValueError("Cloudflare fallback requires cloudflared.")
    if mode == "funnel":
        return mode, read_url(FUNNEL_URL), config, tailscale_cli(), ("plantdoctor", password) if password else None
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


def busy_port(port):
    with socket.socket() as sock:
        sock.settimeout(0.5)
        return sock.connect_ex(("127.0.0.1", port)) == 0


def python_child():
    # The Windows venv redirector spawns a second process. Launch the actual
    # interpreter with the same venv so the recorded PID owns the server.
    env = os.environ.copy()
    if sys.prefix != sys.base_prefix:
        env["__PYVENV_LAUNCHER__"] = sys.executable
    return sys._base_executable, env


def launch(command, name, attach, public=False):
    if name == "tunnel":
        env = {k: v for k, v in os.environ.items()
               if not k.upper().startswith(("GEMINI_", "GOOGLE_API_KEY", "PLANTNET_", "PLANT_DOCTOR_"))}
    else:
        exe, env = python_child()
        command = [exe, *command]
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
    with claim(wait=True) as owned:
        if not owned or STOP.exists():
            return
        url = ""
        try:
            mode, url, config, exe, auth = configuration(mode)
            supervise_children(mode, url, config, exe, auth)
            save(managed=False, stopped=True, mode=mode, url=read_url(FUNNEL_URL) if mode == "funnel" else url)
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            save(managed=False, mode=mode, url=url, error=str(error))
            return 1


def supervise_children(mode, url, config, exe, auth):
    local_url = FUNNEL_ORIGIN if mode == "funnel" else ORIGIN
    port = int(local_url.rsplit(":", 1)[1])
    with child_job() as attach:
        origin = tunnel = None
        origin_retry = tunnel_retry = public_check = 0
        origin_delay = tunnel_delay = 2
        healthy_at = 0
        public_ready = origin_checked = False
        funnel = "waiting for backend" if mode == "funnel" else ""
        origin_error = tunnel_error = ""
        previous = None

        while not STOP.exists():
            now = time.monotonic()
            ready = bool(origin and origin.poll() is None and health(local_url, auth))
            if ready:
                healthy_at, origin_delay, origin_error = now, 2, ""
            elif origin and (origin.poll() is not None or now - healthy_at > 120):
                origin_error = ("FastAPI exited." if origin.poll() is not None else "FastAPI health check timed out.")
                if origin.poll() is None:
                    origin.terminate()
                origin.wait(timeout=5)
                origin, origin_checked = None, False
                origin_retry = now + origin_delay
                origin_delay = min(origin_delay * 2, 60)
                if tunnel and tunnel.poll() is None:
                    tunnel.terminate()
                    tunnel.wait(timeout=5)

            if origin is None and now >= origin_retry and not STOP.exists():
                if busy_port(port):
                    origin_error = f"Origin port {port} is occupied. Existing process was left alone."
                    origin_retry = now + origin_delay
                    origin_delay = min(origin_delay * 2, 60)
                else:
                    origin = launch(["-m", "uvicorn", "src.api.main:app", "--host",
                                     "127.0.0.1", "--port", str(port), "--no-access-log", "--no-proxy-headers"],
                                    "origin", attach, public=mode != "local")
                    healthy_at = now
                    origin_error = "Waiting for FastAPI health."

            if tunnel and tunnel.poll() is not None:
                tunnel, tunnel_retry = None, now + tunnel_delay
                tunnel_delay = min(tunnel_delay * 2, 60)
                if mode == "quick":
                    url = ""

            if ready and mode != "local" and now >= tunnel_retry and not STOP.exists():
                try:
                    if not origin_checked:
                        if not health(local_url, auth, public=True) or not protected_site(local_url, auth):
                            raise ValueError("Origin access protection check failed.")
                        origin_checked = True
                    if STOP.exists():
                        break
                    if mode == "funnel":
                        exe = exe or tailscale_cli()
                        info = tailscale_status(exe)
                        if info["state"] != "Running" or not info.get("magic_dns") or not info.get("url"):
                            raise ValueError(f"Tailscale or MagicDNS is unavailable ({info['state']}).")
                        if url and url != info["url"]:
                            raise ValueError("Tailscale's hostname differs from the saved permanent URL.")
                        if not url:
                            url = info["url"]
                            save_url(FUNNEL_URL, url)
                        if STOP.exists():
                            break
                        ensure_funnel(exe, url)
                        funnel = "configured"
                    elif tunnel is None:
                        command = [str(exe), "tunnel", "--no-autoupdate"]
                        command += ["--config", str(config), "run"] if mode == "named" else ["--url", ORIGIN]
                        tunnel = launch(command, "tunnel", attach)
                    tunnel_retry, tunnel_delay, tunnel_error = now + 10, 2, ""
                except (OSError, ValueError, subprocess.SubprocessError) as error:
                    tunnel_error = str(error) if isinstance(error, ValueError) else funnel_failure(error)
                    if mode == "funnel":
                        funnel = "waiting to retry"
                    tunnel_retry = time.monotonic() + tunnel_delay
                    tunnel_delay = min(tunnel_delay * 2, 60)

            if tunnel and mode == "quick" and not url:
                output = (RUN / "tunnel.log").read_text(encoding="utf-8", errors="replace")
                match = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", output)
                if match:
                    url = match[0]

            route_ready = (origin_checked and (funnel == "configured" or bool(tunnel and tunnel.poll() is None)))
            if not ready or not route_ready:
                public_ready, public_check = False, 0
            elif url and now >= public_check and not STOP.exists():
                public_ready = health(url, auth, public=True) and (public_ready or protected_site(url, auth))
                if public_ready:
                    tunnel_delay = 2
                public_check = time.monotonic() + (20 if public_ready else 5)

            current = dict(managed=True, mode=mode, supervisor_pid=os.getpid(), local_url=local_url,
                           local_healthy=ready, origin_pid=origin.pid if origin else None,
                           url=url or (local_url if mode == "local" else ""), funnel=funnel,
                           public_verified=public_ready, origin_error=origin_error, tunnel_error=tunnel_error)
            if current != previous:
                save(**current)
                previous = current
            for _ in range(12):
                if STOP.exists():
                    break
                time.sleep(0.25)


def start(mode, browser):
    mode, _, _, _, _ = configuration(mode)
    print(f"Internet: {internet_status()}", flush=True)
    for module in ("uvicorn", "fastapi", "torch", "google.genai", "PIL", "multipart"):
        if importlib.util.find_spec(module) is None:
            raise ValueError(f"Missing package {module}. Install requirements.txt in the existing .venv.")
    if not (ROOT / "models/leaf_disease/best.pt").is_file():
        raise ValueError("The trained checkpoint is missing.")
    with control():
        process = None
        with claim() as available:
            if available:
                # Finish any interrupted Stop before starting in another mode.
                if STOP.exists() or mode != "funnel":
                    remove_funnel()
                STOP.unlink(missing_ok=True)
                save(managed=False, mode=mode, starting=True)
        if available:
            exe, env = python_child()
            with (RUN / "supervisor.log").open("ab") as log:
                process = subprocess.Popen([exe, __file__, "supervise", "--mode", mode], env=env,
                                           cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                           creationflags=subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP)
        # Keep Start and Stop serialized until the child owns its lock or has exited.
        if process:
            deadline = time.monotonic() + 8
            while process.poll() is None:
                with claim() as available:
                    if not available:
                        break
                if time.monotonic() >= deadline:
                    process.terminate()
                    process.wait(timeout=5)
                    raise ValueError("The recovery monitor did not initialize. See supervisor.log.")
                time.sleep(0.1)

    deadline = time.monotonic() + 135
    while time.monotonic() < deadline:
        current = status()
        if current.get("mode") and current["mode"] != mode:
            raise ValueError("A different launch mode is running. Stop it before switching modes.")
        if current.get("error"):
            raise ValueError(current["error"])
        if STOP.exists():
            raise ValueError("Startup ended. Check Status for details.")
        if process and process.poll() is not None:
            raise ValueError(f"Recovery monitor exited (code {process.returncode}). See supervisor.log.")
        if current.get("public_verified") or (mode == "local" and current.get("local_healthy")):
            print(f'AI Plant Doctor is ready at {current["url"]}. Recovery monitoring is active.')
            if browser:
                webbrowser.open(current["url"])
            return 0
        time.sleep(1)
    display_status()
    return 1


def display_status():
    internet = internet_status()
    with claim() as available:
        current = status()
    exe = tailscale_cli()
    tailscale = tailscale_status(exe)
    local_url = current.get("local_url") or (FUNNEL_ORIGIN if current.get("mode") == "funnel" else ORIGIN)
    url = current.get("url") or read_url(FUNNEL_URL) or tailscale.get("url")
    _, _, _, _, auth = configuration("local")
    local_ready = not available and health(local_url, auth)
    funnel = "unavailable"
    if exe and tailscale["state"] == "Running":
        try:
            funnel = funnel_status(serve_config(exe), read_url(FUNNEL_URL) or tailscale.get("url", ""))
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
    public = url and url.startswith("https://") and health(url, auth, public=True)
    print(f"Internet: {internet}")
    print(f"FastAPI: {'healthy' if local_ready else 'managed process stopped' if available else 'unhealthy'}")
    print(f"Tailscale: {tailscale['state']}")
    print(f"Funnel: {funnel}")
    print(f"Public HTTPS: {'verified' if public else 'unavailable or unverified'}")
    print(f"Recovery monitoring: {'stopped' if available else 'stopping' if STOP.exists() else 'active'}")
    print(f"Permanent URL: {read_url(FUNNEL_URL) or tailscale.get('url') or 'unavailable'}")
    if STOP.exists() and FUNNEL_OWNER.exists():
        print("Funnel cleanup is pending. Connect Tailscale and run Stop again.")
    for key in ("error", "origin_error", "tunnel_error"):
        if current.get(key):
            print(current[key])
    print(f"Logs: {RUN}")


def stop():
    with control():
        STOP.touch()
        deadline = time.monotonic() + 45
        while True:
            with claim() as available:
                if available:
                    remove_funnel()
                    print("Managed services and recovery monitoring stopped.")
                    return 0
            if time.monotonic() >= deadline:
                raise ValueError("Shutdown is still pending. Check Status, then run Stop again.")
            time.sleep(0.25)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("start", "stop", "status", "supervise"))
    parser.add_argument("--mode", choices=("auto", "funnel", "local", "named", "quick"), default="auto")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--open-browser", action="store_true", help="Open the verified website on this laptop.")
    group.add_argument("--no-browser", dest="open_browser", action="store_false")
    parser.set_defaults(open_browser=False)
    args = parser.parse_args()
    if args.action == "start":
        return start(args.mode, args.open_browser)
    if args.action == "stop":
        return stop()
    if args.action == "status":
        display_status()
        return 0
    return supervise(args.mode)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        print(error, file=sys.stderr)
        sys.exit(1)
