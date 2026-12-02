"""Fixed values for the identity package. Config comes from ``settings.py``."""

from __future__ import annotations

from deep_agent.src.ldap.prompt_config import PRIVILEGED_ROLES

# ── Defaults ─────────────────────────────────────────────────────────────────
DEFAULT_AGENT_NAME = "local-agent"  # when DEPLOYED_AGENT_NAME is unset
DEFAULT_TOKEN_TTL_SECONDS = 300
DEFAULT_SSO_SCOPE = "openid email profile"
SSO_TOKEN_PATH = "/protocol/openid-connect/token"  # appended to SSO_ISSUER_URL

# ── Limits ───────────────────────────────────────────────────────────────────
SA_REGISTRATION_MAX_ATTEMPTS = 5
SA_REGISTRATION_WINDOW_SECONDS = 600
TOKEN_REFRESH_SKEW_SECONDS = 60

SSO_HTTP_TIMEOUT_SECONDS = 15
LOOPBACK_HTTP_TIMEOUT_SECONDS = 30

# ── Service-account check ────────────────────────────────────────────────────
# SA emails look like ``team+name@...``; personal emails have no "+".
SA_EMAIL_MARKER = "+"

# ── Delegation ───────────────────────────────────────────────────────────────
DELEGATION_HEADER = "x-delegation-ticket"
DELEGATION_TICKET_BYTES = 32
DELEGATION_TICKET_TTL_SECONDS = 600

# ── Thread metadata ──────────────────────────────────────────────────────────
THREAD_SOURCE_SCHEDULE = "schedule"

# ── Local vault layout ───────────────────────────────────────────────────────
VAULT_TOKEN_HASH_FILE = ".token.sha256"
VAULT_RECORD_SUFFIX = ".json"
VAULT_FILE_MODE = 0o600
VAULT_DIR_MODE = 0o700
SA_NAME_PATTERN = r"^[a-z0-9][a-z0-9._-]{0,62}$"
# Per-user vault folder. Must start alphanumeric, so "." and ".." are rejected.
VAULT_USER_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._@+-]{0,127}$"

# ── LDAP roles ───────────────────────────────────────────────────────────────
ROLE_DENIED = "denied"
# May add SAs and schedule workflows (same set as eval's developer_only).
DEVELOPER_ROLES = frozenset(PRIVILEGED_ROLES)
# May also manage other users' schedules.
SCHEDULE_ADMIN_ROLES = frozenset({"owners", "admins"})
