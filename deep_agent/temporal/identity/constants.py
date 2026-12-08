"""Fixed values for the identity package. Config comes from ``settings.py``."""

from __future__ import annotations

# ── Defaults ─────────────────────────────────────────────────────────────────
DEFAULT_AGENT_NAME = "local-agent"  # when DEPLOYED_AGENT_NAME is unset
DEFAULT_TOKEN_TTL_SECONDS = 300
DEFAULT_SSO_SCOPE = "openid email profile"
SSO_DISCOVERY_PATH = "/.well-known/openid-configuration"
SSO_TOKEN_PATH = (
    "/protocol/openid-connect/token"  # Keycloak fallback if discovery fails
)
SSO_TOKEN_URL_ENV = "SSO_TOKEN_URL"  # optional override

# ── Limits ───────────────────────────────────────────────────────────────────
SA_REGISTRATION_MAX_ATTEMPTS = 5
SA_REGISTRATION_WINDOW_SECONDS = 600
TOKEN_REFRESH_SKEW_SECONDS = 60

SSO_HTTP_TIMEOUT_SECONDS = 15
LOOPBACK_HTTP_TIMEOUT_SECONDS = 30

# ── Service-account check (token fallback only when LDAP is down) ───────────
SA_TOKEN_SURNAME = "service account"
SA_SURNAME_CLAIMS = ("sn", "family_name")

# ── Delegation ───────────────────────────────────────────────────────────────
DELEGATION_HEADER = "x-delegation-ticket"
DELEGATION_TICKET_BYTES = 32
DELEGATION_TICKET_TTL_SECONDS = 300  # upper bound; revoked when the call ends
DELEGATION_KEY_PREFIX = "sched_delegation:"  # + sha256(ticket)

# ── Thread metadata ──────────────────────────────────────────────────────────
THREAD_SOURCE_SCHEDULE = "temporal_workflow"  # value the UI groups on

# ── Local vault layout ───────────────────────────────────────────────────────
VAULT_BACKEND_LOCAL = "local"
VAULT_BACKEND_HASHICORP = "hashicorp"
VAULT_DEFAULT_KV_MOUNT = "secret"
# Local backend folder when SCHEDULE_VAULT_PATH is empty.
LOCAL_VAULT_DEFAULT_PATH = ".vault"
VAULT_HTTP_TIMEOUT_SECONDS = 10
VAULT_TOKEN_RENEW_SKEW_SECONDS = 60
VAULT_K8S_JWT_PATH = "/var/run/secrets/kubernetes.io/serviceaccount/token"
VAULT_TOKEN_HASH_FILE = ".token.sha256"
VAULT_RECORD_SUFFIX = ".json"
VAULT_LOCK_FILE = ".lock"
VAULT_FILE_MODE = 0o600
VAULT_DIR_MODE = 0o700
SA_NAME_PATTERN = r"^[a-z0-9][a-z0-9._-]{0,62}$"
# Per-user vault folder. Must start alphanumeric, so "." and ".." are rejected.
# Per-owner vault folder: the user's ``sub``. Path-safe (no "/" or leading "."),
# but allows characters real providers use (UUIDs, "auth0|123", ...).
VAULT_USER_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._@|:+-]{0,254}$"
# Storage folder used in place of the org when the agent has none. Can never be
# an org name (must start alphanumeric), so "acme" and "acme/foo" never overlap.
NO_ORG_DIR = "_"
# Separates org, agent, user and name in schedule IDs and task queue names.
ID_SEPARATOR = ":"

# ── LDAP roles ───────────────────────────────────────────────────────────────
ROLE_DENIED = "denied"
# Which roles are developers is configured: SCHEDULE_DEVELOPER_ROLES
# (see settings.role_policy).
