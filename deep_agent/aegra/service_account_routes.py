"""Service account routes. Developers only; each user sees only their own SAs.

  POST   /api/schedules/service-accounts        register
  GET    /api/schedules/service-accounts        list (names only)
  PUT    /api/schedules/service-accounts/{sa}   rotate credentials
  DELETE /api/schedules/service-accounts/{sa}   remove

Bodies carry ciphertext only; nothing here decrypts.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from deep_agent.temporal.identity import identity
from deep_agent.temporal.identity.errors import IdentityError

router = APIRouter(prefix="/api/schedules/service-accounts", tags=["service-accounts"])


class RegisterServiceAccountRequest(BaseModel):
    """New SA. ``ciphertext`` is the encrypted ``{username, password}``."""

    sa_name: str
    ciphertext: str = Field(repr=False)


class RotateServiceAccountRequest(BaseModel):
    """New ciphertext for an existing SA."""

    ciphertext: str = Field(repr=False)


async def identity_error_handler(_: Request, exc: Exception) -> JSONResponse:
    """Return each identity error with its HTTP status."""
    assert isinstance(exc, IdentityError)
    return JSONResponse(status_code=int(exc.status_code), content={"detail": str(exc)})


@router.post("", status_code=201)
async def register_service_account(
    request: Request, body: RegisterServiceAccountRequest
) -> dict[str, Any]:
    """Login test, SA check, then store."""
    caller = await identity.authorizer.developer(request)
    record = await identity.broker.register(body.sa_name, body.ciphertext, caller.owner)
    return {"sa_name": record.sa_name}


@router.get("")
async def list_service_accounts(request: Request) -> list[dict[str, Any]]:
    """Caller's SA names."""
    caller = await identity.authorizer.developer(request)
    records = await identity.broker.list_usable(caller.owner)
    return [{"sa_name": r.sa_name} for r in records]


@router.put("/{sa_name}")
async def rotate_service_account(
    request: Request, sa_name: str, body: RotateServiceAccountRequest
) -> dict[str, str]:
    """Same checks as register."""
    caller = await identity.authorizer.developer(request)
    await identity.broker.update(sa_name, body.ciphertext, caller.owner)
    return {"sa_name": sa_name}


@router.delete("/{sa_name}")
async def delete_service_account(request: Request, sa_name: str) -> dict[str, str]:
    """Delete one of the caller's SAs."""
    caller = await identity.authorizer.developer(request)
    await identity.broker.remove(sa_name, caller.owner)
    return {"sa_name": sa_name, "status": "deleted"}
