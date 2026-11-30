"""The composer's gate: a dependency over `/api`, and the login that is outside it."""

from __future__ import annotations

import logging
from typing import Annotated, Any

from fastapi import APIRouter, Cookie, Depends, Header, Response

from qmc import credential
from qmc import session as session_module
from qmc.access import Access, bearer_of
from qmc.admin import LoginRequest, LoginThrottle, deny_cross_site, refusal
from qmc.logs import SERVER_LOGGER

logger = logging.getLogger(f"{SERVER_LOGGER}.composer_auth")


def build_dependency(access: Access):
    async def require_composer(
        authorization: Annotated[str | None, Header()] = None,
        qmc_admin: Annotated[str | None, Cookie()] = None,
        qmc_composer: Annotated[str | None, Cookie()] = None,
        x_qmc_admin_token: Annotated[str | None, Header()] = None,
    ) -> None:
        if access.admits_composer(
            authorization=authorization, admin_cookie=qmc_admin, composer_cookie=qmc_composer, token=x_qmc_admin_token
        ):
            return
        # A wrong key is a different mistake from a missing password, and a script wants to be told which.
        if bearer_of(authorization) and access.settings.server.api_key:
            raise refusal("Missing or invalid API key.", 401, "invalid_api_key")
        raise refusal("The composer requires its password.", 401, "composer_login_required")

    return require_composer


def build_session_router(access: Access, throttle: LoginThrottle) -> APIRouter:
    """Logging in, which by definition cannot require being logged in (but keeps the cross-site check)."""
    router = APIRouter(prefix="/api/composer", tags=["composer"], dependencies=[Depends(deny_cross_site)])

    @router.get("/session")
    async def status(
        qmc_admin: Annotated[str | None, Cookie()] = None,
        qmc_composer: Annotated[str | None, Cookie()] = None,
        x_qmc_admin_token: Annotated[str | None, Header()] = None,
    ) -> dict[str, Any]:
        required = access.composer_required()
        authenticated = access.is_admin(qmc_admin, x_qmc_admin_token) or access.composer_sessions.validate(qmc_composer)
        return {"required": required, "authenticated": authenticated or not required}

    @router.post("/session", status_code=204)
    async def log_in(body: LoginRequest, response: Response) -> None:
        wait = throttle.retry_after()
        if wait > 0:
            raise refusal(f"Too many attempts. Try again in {wait:.0f} seconds.", 429, "too_many_attempts")
        if not credential.COMPOSER.is_set():
            raise refusal("No composer password is set on this server.", 409, "no_password_set")
        if not credential.COMPOSER.verify(body.password):
            throttle.record_failure()
            logger.warning("composer login failed")  # WARNING so it lands in the Logs view
            raise refusal("Incorrect password.", 401, "invalid_password")
        throttle.record_success()
        token = access.composer_sessions.create()
        response.set_cookie(session_module.COMPOSER_COOKIE, token, httponly=True, samesite="strict", path="/")
        logger.info("composer logged in")

    @router.delete("/session", status_code=204)
    async def log_out(response: Response, qmc_composer: Annotated[str | None, Cookie()] = None) -> None:
        access.composer_sessions.revoke(qmc_composer)
        response.delete_cookie(session_module.COMPOSER_COOKIE, path="/")

    return router
