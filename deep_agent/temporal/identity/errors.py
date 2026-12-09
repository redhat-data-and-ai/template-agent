"""Identity errors. Each has an HTTP status; messages never contain secrets."""

from __future__ import annotations

from http import HTTPStatus

PERSONAL_ACCOUNT_MESSAGE = (
    "Personal credentials are not allowed. Use a service account."
)


class IdentityError(Exception):
    """Base identity error."""

    status_code: int = HTTPStatus.INTERNAL_SERVER_ERROR
    default_message: str = "Identity module error"

    def __init__(self, message: str | None = None) -> None:
        """Fall back to the class default message."""
        super().__init__(message or self.default_message)


class ServiceAccountRequired(IdentityError):
    """No service account given."""

    status_code = HTTPStatus.BAD_REQUEST
    default_message = (
        "A service account (service_account) is required for scheduled runs"
    )


class InvalidServiceAccountName(IdentityError):
    """Service account name is not path-safe."""

    status_code = HTTPStatus.BAD_REQUEST
    default_message = "Invalid service account name"


class InvalidVaultUser(IdentityError):
    """The user's ``sub`` is missing or not path-safe."""

    status_code = HTTPStatus.BAD_REQUEST
    default_message = "Token has no usable subject (sub)"


class ServiceAccountForbidden(IdentityError):
    """SA not found, or not allowed. Both return 403 so names are not leaked."""

    status_code = HTTPStatus.FORBIDDEN
    default_message = "Service account not found or not permitted"


class AccessDenied(IdentityError):
    """LDAP check denied the caller or schedule owner."""

    status_code = HTTPStatus.FORBIDDEN
    default_message = "Access denied: not a member of any configured LDAP group"


class DeveloperAccessRequired(IdentityError):
    """Caller or schedule owner is not a developer."""

    status_code = HTTPStatus.FORBIDDEN
    default_message = (
        "Developer access required (owners, admins or builders) to manage schedules"
        " and service accounts"
    )


class ServiceAccountExists(IdentityError):
    """SA name already exists in this user's folder."""

    status_code = HTTPStatus.CONFLICT
    default_message = "Service account already registered"


class TestConnectionFailed(IdentityError):
    """SSO login failed, or token is from another realm."""

    __test__ = False  # not a pytest test class
    status_code = HTTPStatus.UNPROCESSABLE_ENTITY
    default_message = "Test connection failed"


class PersonalAccountRejected(IdentityError):
    """LDAP (or the token, if LDAP cannot answer) says it is not a service account."""

    status_code = HTTPStatus.UNPROCESSABLE_ENTITY
    default_message = PERSONAL_ACCOUNT_MESSAGE


class RateLimited(IdentityError):
    """Too many attempts by one caller."""

    status_code = HTTPStatus.TOO_MANY_REQUESTS
    default_message = "Too many service account registration attempts, try again later"


class SALoginFailed(IdentityError):
    """SA login failed at run time. The run fails; no fallback."""

    status_code = HTTPStatus.UNAUTHORIZED
    default_message = "Service account login failed"


class SSOUnavailable(SALoginFailed):
    """SSO unreachable, failing or throttling us (network error, 5xx, 429).

    Temporary: the run is retried and the schedule is not paused.
    """

    status_code = HTTPStatus.SERVICE_UNAVAILABLE
    default_message = "SSO is unavailable"


class ServiceAccountChanged(IdentityError):
    """The SA was updated or removed while a login was in flight.

    Temporary: the run is retried and reads the current vault entry.
    """

    status_code = HTTPStatus.SERVICE_UNAVAILABLE
    default_message = "Service account changed during login; retrying"


class CredentialDecryptionFailed(IdentityError):
    """Neither the current nor the previous key could decrypt."""

    status_code = HTTPStatus.UNPROCESSABLE_ENTITY
    default_message = "Could not decrypt service account credentials"


class VaultAccessDenied(IdentityError):
    """Vault token missing or wrong."""

    status_code = HTTPStatus.SERVICE_UNAVAILABLE
    default_message = "Secret store unavailable"


class SchedulingDisabled(IdentityError):
    """Scheduling settings are invalid; scheduling is off, chat is unaffected."""

    status_code = HTTPStatus.SERVICE_UNAVAILABLE
    default_message = "Scheduled runs are disabled: invalid configuration"


class DelegationUnavailable(IdentityError):
    """Can't hand the run's user to the agent: Redis down or key not set."""

    status_code = HTTPStatus.SERVICE_UNAVAILABLE
    default_message = "Scheduled run handoff unavailable (Redis)"


class StoredRecordInvalid(IdentityError):
    """A stored service account entry is corrupted or unreadable."""

    status_code = HTTPStatus.SERVICE_UNAVAILABLE
    default_message = "Stored service account data is invalid"
