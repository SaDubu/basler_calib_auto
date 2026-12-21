"""로그인과 역할 (작업자 / 검수자 / 관리자).

- 사용자 목록은 data/users.json 에 저장한다 (비밀번호는 PBKDF2-SHA256 해시만, 원문은 저장하지 않음).
  사용자 추가·삭제는 명령줄로만 한다: `python -m app.cli user add 이름 --role worker`.
- 로그인하면 서명한 쿠키(HttpOnly)를 준다. 서명 키는 data/.auth_secret (처음 실행 때 만듦).
- config/app.yaml 의 auth.enabled 가 false(기본)면 로그인 없이 모두 'local'(관리자)로 동작한다 (지금처럼 혼자 쓸 때).
  외부에서 접속하게 할 때는 반드시 켠다.

    store = UserStore(data_root / "users.json")
    store.add("kim", "비밀번호", "worker")
    auth = Auth(store, secret_path, enabled=True)
    token = auth.login("kim", "비밀번호")
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from annotate.workflow import ROLES

COOKIE = "bca_session"  # 로그인 쿠키 이름
SESSION_HOURS = 12  # 로그인 유지 시간 (시간)
PBKDF2_ITER = 200_000  # 비밀번호 해시 반복 수
PUBLIC_PATHS = ("/api/auth/",)  # 로그인 없이 부를 수 있는 API


class AuthError(ValueError):
    """사용자 이름·비밀번호·역할이 잘못되었을 때."""


@dataclass(frozen=True)
class User:
    """로그인한 사용자."""
    name: str  # 이름
    role: str  # worker / reviewer / admin

    def to_dict(self) -> dict[str, str]:
        """화면용 dict.

        반환:
            {name, role}.
        """
        return {"name": self.name, "role": self.role}


LOCAL_USER = User("local", "admin")  # 로그인을 끈 상태에서 쓰는 사용자


def _hash(password: str, salt: bytes, iterations: int = PBKDF2_ITER) -> str:
    """비밀번호 해시 (PBKDF2-SHA256, 16진수).

    인자:
        password: 비밀번호 원문.
        salt: 소금 값.
        iterations: 반복 수.

    반환:
        해시 문자열.
    """
    return hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations).hex()


class UserStore:
    """사용자 목록 파일 (data/users.json)."""

    def __init__(self, path: str | Path):
        """파일 경로를 정한다 (파일은 처음 추가할 때 만든다).

        인자:
            path: users.json 경로.
        """
        self.path = Path(path)  # 사용자 파일
        self._lock = threading.Lock()  # 파일 쓰기 보호

    def _read(self) -> dict[str, Any]:
        """파일 내용 (없으면 빈 dict).

        반환:
            {이름: {role, salt, hash, iterations}}.
        """
        if not self.path.is_file():
            return {}
        return json.loads(self.path.read_text(encoding="utf-8")).get("users", {})

    def _write(self, users: dict[str, Any]) -> None:
        """파일에 쓴다 (임시 파일 → 바꿔치기).

        인자:
            users: 사용자 dict.
        """
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"users": users}, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, self.path)

    def add(self, name: str, password: str, role: str) -> None:
        """사용자를 추가하거나 비밀번호·역할을 바꾼다.

        인자:
            name: 이름 (영문·숫자·_·-·한글, 1~32자).
            password: 비밀번호 (8자 이상).
            role: worker / reviewer / admin.

        예외:
            AuthError: 이름·비밀번호·역할이 규칙에 맞지 않을 때.
        """
        if not name or len(name) > 32 or not all(c.isalnum() or c in "_-" for c in name):
            raise AuthError("이름은 1~32자의 글자·숫자·_·- 만 쓸 수 있습니다.")
        if len(password) < 8:
            raise AuthError("비밀번호는 8자 이상이어야 합니다.")
        if role not in ROLES:
            raise AuthError(f"역할은 {', '.join(ROLES)} 중 하나입니다.")
        salt = secrets.token_bytes(16)
        with self._lock:
            users = self._read()
            users[name] = {"role": role, "salt": salt.hex(), "hash": _hash(password, salt), "iterations": PBKDF2_ITER}
            self._write(users)

    def remove(self, name: str) -> bool:
        """사용자를 지운다.

        인자:
            name: 이름.

        반환:
            있었으면 True.
        """
        with self._lock:
            users = self._read()
            found = users.pop(name, None) is not None
            if found:
                self._write(users)
            return found

    def list(self) -> list[dict[str, str]]:
        """사용자 목록 (이름·역할만).

        반환:
            [{name, role}].
        """
        return [{"name": n, "role": u["role"]} for n, u in sorted(self._read().items())]

    def verify(self, name: str, password: str) -> User | None:
        """이름·비밀번호가 맞으면 사용자, 아니면 None (시간 차로 맞는 이름을 알아내지 못하게 항상 해시 계산).

        인자:
            name: 이름.
            password: 비밀번호.

        반환:
            User 또는 None.
        """
        u = self._read().get(name)
        salt = bytes.fromhex(u["salt"]) if u else b"\0" * 16
        h = _hash(password, salt, int(u["iterations"]) if u else PBKDF2_ITER)
        if u and hmac.compare_digest(h, u["hash"]):
            return User(name, u["role"])
        return None


class Auth:
    """로그인 켜짐 여부, 쿠키 서명·확인."""

    def __init__(self, store: UserStore, secret_path: str | Path, enabled: bool = False):
        """서명 키를 읽거나 만든다.

        인자:
            store: 사용자 목록.
            secret_path: 서명 키 파일 경로.
            enabled: 로그인을 쓸지.
        """
        self.store = store  # 사용자 목록
        self.enabled = enabled  # 로그인 사용 여부
        p = Path(secret_path)
        if enabled:
            if not p.is_file():
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(secrets.token_hex(32), encoding="utf-8")
            self._secret = bytes.fromhex(p.read_text(encoding="utf-8").strip())  # 서명 키
        else:
            self._secret = secrets.token_bytes(32)

    def _sign(self, payload: bytes) -> str:
        """서명 (HMAC-SHA256, base64url).

        인자:
            payload: 서명할 내용.

        반환:
            서명 문자열.
        """
        return base64.urlsafe_b64encode(hmac.new(self._secret, payload, hashlib.sha256).digest()).decode().rstrip("=")

    def login(self, name: str, password: str) -> tuple[str, User]:
        """비밀번호를 확인하고 쿠키 값(토큰)을 만든다.

        인자:
            name: 이름.
            password: 비밀번호.

        반환:
            (토큰, 사용자).

        예외:
            AuthError: 이름 또는 비밀번호가 틀릴 때 (어느 쪽인지는 알려주지 않음).
        """
        user = self.store.verify(name, password)
        if user is None:
            time.sleep(0.5)   # 빠르게 여러 번 맞혀 보는 것을 늦춘다
            raise AuthError("이름 또는 비밀번호가 맞지 않습니다.")
        exp = int(time.time()) + SESSION_HOURS * 3600
        payload = base64.urlsafe_b64encode(json.dumps([user.name, user.role, exp]).encode()).decode().rstrip("=")
        return f"{payload}.{self._sign(payload.encode())}", user

    def user_from_token(self, token: str | None) -> User | None:
        """쿠키 값으로 사용자를 찾는다 (서명이 틀리거나 시간이 지났거나 지워진 사용자면 None).

        인자:
            token: 쿠키 값.

        반환:
            User 또는 None.
        """
        if not self.enabled:
            return LOCAL_USER
        if not token or "." not in token:
            return None
        payload, sig = token.rsplit(".", 1)
        if not hmac.compare_digest(sig, self._sign(payload.encode())):
            return None
        try:
            name, role, exp = json.loads(base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4)))
        except (ValueError, TypeError):
            return None
        if exp < time.time():
            return None
        current = {u["name"]: u["role"] for u in self.store.list()}
        if current.get(name) != role:   # 지워졌거나 역할이 바뀐 사용자는 다시 로그인
            return None
        return User(name, role)


class AuthMiddleware:
    """로그인을 켠 경우 /api/*, /ws/* 요청에 로그인 쿠키를 요구하는 ASGI 미들웨어 (HTTP·WebSocket 모두).

    확인한 사용자는 scope['state']['user'] 에 넣어 API 가 쓰게 한다 (로그인을 껐으면 LOCAL_USER).
    """

    def __init__(self, app, auth: Auth):
        """감쌀 앱과 Auth 를 받는다.

        인자:
            app: ASGI 앱.
            auth: Auth.
        """
        self.app = app  # 감싼 앱
        self.auth = auth  # 로그인 확인

    @staticmethod
    def _cookie(scope) -> str | None:
        """요청 헤더에서 로그인 쿠키 값을 꺼낸다.

        인자:
            scope: ASGI scope.

        반환:
            쿠키 값 또는 None.
        """
        for k, v in scope.get("headers") or []:
            if k == b"cookie":
                for part in v.decode("latin-1").split(";"):
                    name, _, value = part.strip().partition("=")
                    if name == COOKIE:
                        return value
        return None

    async def __call__(self, scope, receive, send):
        """요청 하나를 검사하고 통과하면 앱으로 넘긴다.

        인자:
            scope: ASGI scope.
            receive: ASGI receive.
            send: ASGI send.
        """
        if scope["type"] not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return
        user = self.auth.user_from_token(self._cookie(scope))
        scope.setdefault("state", {})["user"] = user
        path = scope.get("path", "")
        protected = (path.startswith("/api/") or path.startswith("/ws/")) and not path.startswith(PUBLIC_PATHS)
        if user is None and protected:
            if scope["type"] == "websocket":
                await send({"type": "websocket.close", "code": 1008})
                return
            body = json.dumps({"detail": "로그인이 필요합니다."}, ensure_ascii=False).encode("utf-8")
            await send({"type": "http.response.start", "status": 401,
                        "headers": [(b"content-type", b"application/json; charset=utf-8"),
                                    (b"content-length", str(len(body)).encode())]})
            await send({"type": "http.response.body", "body": body})
            return
        await self.app(scope, receive, send)


def current_user(request) -> User:
    """요청의 로그인 사용자 (미들웨어가 넣은 값, 없으면 LOCAL_USER).

    인자:
        request: FastAPI Request.

    반환:
        User.
    """
    return getattr(request.state, "user", None) or LOCAL_USER
