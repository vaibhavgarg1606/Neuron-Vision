"""Anonymous ownership of analyses.

The app has no user accounts, so each browser gets a random, HttpOnly cookie. An analysis is only readable with
the cookie that created it. This is a bearer secret, not authentication: anyone holding the cookie value is the
"owner", and it says nothing about who the person is.
"""
import re
import secrets
from typing import Any, Optional

from django.conf import settings

from ..infrastructure import config

_OWNER_TOKEN_RE = re.compile(r"^[A-Za-z0-9_-]{32,64}$")
_COOKIE_MAX_AGE_SECONDS = 24 * 60 * 60


def get_owner_id(request: Any) -> Optional[str]:
    token = request.COOKIES.get(config.owner_cookie_name())
    return token if token and _OWNER_TOKEN_RE.match(token) else None


def new_owner_id() -> str:
    return secrets.token_urlsafe(32)


def set_owner_cookie(response: Any, owner_id: str) -> None:
    response.set_cookie(
        config.owner_cookie_name(),
        owner_id,
        max_age=_COOKIE_MAX_AGE_SECONDS,
        httponly=True,
        samesite="None",
        secure=not settings.DEBUG,
        path=config.owner_cookie_path(),
    )
