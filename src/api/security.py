"""Origin-side access control and bounded admission for expensive requests."""
import asyncio
import base64
import binascii
import hashlib
import hmac
import os
import re
import secrets
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from http.cookies import SimpleCookie, CookieError
from pathlib import Path

from anyio import fail_after
from starlette.responses import JSONResponse

from src.ai.preprocessing.image_validator import MAX_IMAGE_SIZE_BYTES


class RequestGuard:
    def __init__(self, app):
        self.app = app
        password = os.getenv("PLANT_DOCTOR_ACCESS_PASSWORD", "")
        mode = os.getenv("PLANT_DOCTOR_ACCESS_MODE", "anonymous").strip().lower()
        if mode not in ("anonymous", "password") or (mode == "password" and (len(password) < 24 or not password.isascii())):
            raise ValueError("Invalid Plant Doctor access mode or shared password.")
        if mode == "anonymous":
            password = ""
        self.user_limit = int(os.getenv("PLANT_DOCTOR_DAILY_USER_LIMIT", "20"))
        self.global_limit = int(os.getenv("PLANT_DOCTOR_DAILY_GLOBAL_LIMIT", "100"))
        if min(self.user_limit, self.global_limit) < 0:
            raise ValueError("Daily limits must be nonnegative.")
        directory = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "AI-Plant-Doctor"
        directory.mkdir(exist_ok=True, parents=True)
        self.db = directory / "daily-usage.sqlite3"
        with closing(sqlite3.connect(self.db)) as db:
            db.execute("CREATE TABLE IF NOT EXISTS usage(day TEXT, visitor TEXT, n INTEGER, PRIMARY KEY(day,visitor))")
        self.credential = hashlib.sha256(f"plantdoctor:{password}".encode()).digest() if password else None
        self.slots = asyncio.Semaphore(2)
        self.waiting = False
        self.limits = {"/predict": MAX_IMAGE_SIZE_BYTES + 65536, "/chat": 65536}
        self.expensive = {"/predict": "POST", "/chat": "POST", "/weather": "GET"}

    def reserve(self, visitor):
        day = datetime.now(timezone.utc).date().isoformat()
        with closing(sqlite3.connect(self.db)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("DELETE FROM usage WHERE day != ?", (day,))
            for key, limit in (("global", self.global_limit), (visitor, self.user_limit)):
                row = db.execute("SELECT n FROM usage WHERE day=? AND visitor=?", (day, key)).fetchone()
                if (row[0] if row else 0) >= limit:
                    return False
            db.executemany("INSERT INTO usage VALUES (?,?,1) ON CONFLICT(day,visitor) DO UPDATE SET n=n+1",
                           [(day, "global"), (day, visitor)])
            return True

    async def acquire_slot(self):
        if not self.slots.locked():
            await self.slots.acquire()
            return True
        if self.waiting:
            return False
        self.waiting = True
        try:
            with fail_after(15):
                await self.slots.acquire()
            return True
        except TimeoutError:
            return False
        finally:
            self.waiting = False

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        headers = dict(scope["headers"])
        path = scope["path"]
        if self.credential is not None:
            scheme, _, encoded = headers.get(b"authorization", b"").partition(b" ")
            try:
                supplied = base64.b64decode(encoded, validate=True) if scheme.lower() == b"basic" else b""
            except (ValueError, binascii.Error):
                supplied = b""
            if not hmac.compare_digest(hashlib.sha256(supplied).digest(), self.credential):
                response = JSONResponse({"detail": "Sign in to AI Plant Doctor."}, 401,
                                        headers={"WWW-Authenticate": 'Basic realm="AI Plant Doctor", charset="UTF-8"',
                                                 "Cache-Control": "no-store"})
                return await response(scope, receive, send)
        is_expensive = self.expensive.get(path) == scope["method"]
        if is_expensive and headers.get(b"sec-fetch-site") == b"cross-site":
            response = JSONResponse({"detail": "Cross-site requests are blocked."}, 403)
            return await response(scope, receive, send)
        cookie = SimpleCookie()
        try:
            cookie.load(headers.get(b"cookie", b"").decode("latin1"))
        except CookieError:
            cookie.clear()
        token = cookie.get("plant_visitor")
        visitor = token.value if token and re.fullmatch("[a-f0-9]{32}", token.value) else None
        if visitor is None and (path == "/" or is_expensive):
            visitor = secrets.token_hex(16)
            original_send = send
            secure = "; Secure" if os.getenv("PLANT_DOCTOR_PUBLIC_LAUNCH") == "1" else ""
            async def send(message):
                if message["type"] == "http.response.start":
                    value = f"plant_visitor={visitor}; Path=/; Max-Age=86400; HttpOnly; SameSite=Lax{secure}"
                    message.setdefault("headers", []).append((b"set-cookie", value.encode()))
                await original_send(message)
        if not is_expensive:
            return await self.app(scope, receive, send)
        if path in self.limits:
            size = headers.get(b"content-length", b"")
            if not size.isdigit() or len(size) > 10:
                response = JSONResponse({"detail": "A valid Content-Length is required."}, 411)
                return await response(scope, receive, send)
            if int(size) > self.limits[path]:
                response = JSONResponse({"detail": "Request exceeds the upload size limit."}, 413)
                return await response(scope, receive, send)
        if not await self.acquire_slot():
            response = JSONResponse({"detail": "The laptop is busy. Please retry shortly."}, 503,
                                    headers={"Retry-After": "5"})
            return await response(scope, receive, send)

        async def no_store(message):
            if message["type"] == "http.response.start":
                message.setdefault("headers", []).append((b"cache-control", b"no-store"))
            await send(message)

        try:
            try:
                allowed = self.reserve(visitor)
            except sqlite3.Error:
                return await JSONResponse({"detail": "Usage checks are temporarily unavailable. Please try again."}, 503)(scope, receive, send)
            if not allowed:
                return await JSONResponse({"detail": "The daily usage limit has been reached. Please try again after midnight UTC."}, 429)(scope, receive, send)
            await self.app(scope, receive, no_store)
        finally:
            self.slots.release()
