"""로그인 API (/api/auth/*). 로그인을 꺼 두면 항상 'local'(관리자)로 응답한다."""
from __future__ import annotations

import asyncio

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from .auth import COOKIE, SESSION_HOURS, Auth, AuthError, current_user


class LoginBody(BaseModel):
    """요청 본문: 이름과 비밀번호."""
    name: str  # 사용자 이름
    password: str  # 비밀번호


def auth_router(auth: Auth) -> APIRouter:
    """로그인·로그아웃·내 정보 API 를 만든다.

    인자:
        auth: Auth.

    반환:
        APIRouter.
    """
    router = APIRouter()

    @router.get("/api/auth/me")
    def me(request: Request):
        """로그인 사용 여부와 지금 사용자 (로그인 전이면 user=None).

        인자:
            request: 요청.

        반환:
            {enabled, user}.
        """
        user = getattr(request.state, "user", None)
        return {"enabled": auth.enabled, "user": user.to_dict() if user else None}

    @router.post("/api/auth/login")
    async def login(body: LoginBody, request: Request):
        """이름·비밀번호를 확인하고 로그인 쿠키를 준다.

        인자:
            body: 요청 본문.
            request: 요청 (https 여부 확인).

        반환:
            {user} + Set-Cookie.
        """
        if not auth.enabled:
            return {"user": current_user(request).to_dict()}
        try:
            token, user = await asyncio.to_thread(auth.login, body.name, body.password)
        except AuthError as e:
            raise HTTPException(401, str(e)) from e
        resp = JSONResponse({"user": user.to_dict()})
        resp.set_cookie(COOKIE, token, max_age=SESSION_HOURS * 3600, httponly=True, samesite="lax",
                        secure=request.url.scheme == "https")
        return resp

    @router.post("/api/auth/logout")
    def logout():
        """로그인 쿠키를 지운다.

        반환:
            {ok: True}.
        """
        resp = JSONResponse({"ok": True})
        resp.delete_cookie(COOKIE)
        return resp

    return router
