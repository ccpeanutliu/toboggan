"""HTTP bearer authentication at the ASGI boundary (RFC 6750 §§2.1, 3).

Use pure ASGI so streaming, disconnect notifications and lifespan pass through
unchanged. Keep only a digest in the application's middleware configuration.
"""

import re
from hashlib import sha256
from secrets import compare_digest

from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from engine.server.protocol import error_body


def key_digest(key: str) -> bytes:
    if not re.fullmatch(r"[A-Za-z0-9._~+/-]+=*", key):
        raise ValueError("TOBOGGAN_API_KEY must be a non-empty RFC 6750 bearer token")
    return sha256(key.encode("ascii")).digest()


class BearerAuth:
    def __init__(self, app: ASGIApp, *, digest: bytes):
        self.app = app
        self.digest = digest

    def _authorized(self, scope: Scope) -> bool:
        values = [v for name, v in scope["headers"] if name.lower() == b"authorization"]
        if len(values) != 1:
            return False
        scheme, _, token = values[0].partition(b" ")
        if scheme.lower() != b"bearer":
            return False
        return compare_digest(sha256(token.lstrip(b" ")).digest(), self.digest)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if (
            scope["type"] != "http"
            or (scope["method"] == "GET" and scope["path"] == "/health")
            or self._authorized(scope)
        ):
            await self.app(scope, receive, send)
            return
        response = JSONResponse(
            error_body("Missing or invalid API key.", "AuthenticationError", 401),
            status_code=401,
            headers={"WWW-Authenticate": "Bearer", "Cache-Control": "no-store"},
        )
        await response(scope, receive, send)
