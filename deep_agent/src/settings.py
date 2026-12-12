"""Settings configuration for the template agent.

All operational defaults live HERE. No env vars needed for basic operation.
Override via environment variables only when deploying to a different context.

Hierarchy (highest wins):
  1. Environment variables (set by orchestrator, compose, or shell)
  2. .env file (secrets only — keys, passwords, credentials)
  3. Defaults below (tuned for containerized demo stack)
"""

from typing import Literal, Optional
from urllib.parse import urlparse

from dotenv import load_dotenv
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings

from deep_agent.src.exceptions import AppException, ErrorCodes
from deep_agent.utils.pylogger import get_python_logger

logger = get_python_logger()

_DEV_PUBLIC_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})

SafetyThreshold = Literal[
    "BLOCK_NONE",
    "BLOCK_LOW_AND_ABOVE",
    "BLOCK_MEDIUM_AND_ABOVE",
    "BLOCK_ONLY_HIGH",
]

try:
    load_dotenv()
except Exception as e:
    logger.warning(f"Could not load .env file: {e}")


class Settings(BaseSettings):
    """All agent settings with production-ready defaults.

    Grouped by concern. Every field has a sensible default so the agent
    starts with zero configuration beyond secrets in .env.
    """

    # ── Server ────────────────────────────────────────────────────────
    AGENT_HOST: str = Field(default="0.0.0.0")
    AGENT_PORT: int = Field(default=5002)
    SSL_KEYFILE: Optional[str] = Field(default=None)
    SSL_CERTFILE: Optional[str] = Field(default=None)

    @property
    def get_ssl_keyfile_path(self) -> Optional[str]:
        """Return SSL key file path if configured, else None."""
        return None if not self.SSL_KEYFILE else self.SSL_KEYFILE

    @property
    def get_ssl_certfile_path(self) -> Optional[str]:
        """Return SSL cert file path if configured, else None."""
        return None if not self.SSL_CERTFILE else self.SSL_CERTFILE

    # ── Logging ───────────────────────────────────────────────────────
    PYTHON_LOG_LEVEL: str = Field(default="INFO")
    REQUEST_LOGGING_ENABLED: bool = Field(default=True)
    REQUEST_LOG_HEADERS: bool = Field(default=True)
    REQUEST_LOG_BODY: bool = Field(default=True)
    REQUEST_LOG_BODY_MAX_SIZE: int = Field(default=10240)

    # ── Security ──────────────────────────────────────────────────────
    REQUEST_BODY_MAX_SIZE: int = Field(
        default=10 * 1024 * 1024,  # 10MB
        description="Maximum request body size in bytes (DoS protection)",
    )

    # ── Upload (POST /upload → agent data directory) ──────────────────
    UPLOAD_ENABLED: bool = Field(default=False)
    DATA_PATH: str = Field(
        default="/app/data",
        description="Writable directory holding the live data tree and staging dirs",
    )
    UPLOAD_MAX_ARCHIVE_BYTES: int = Field(default=10 * 1024 * 1024)  # 10MB
    UPLOAD_MAX_EXTRACTED_BYTES: int = Field(default=30 * 1024 * 1024)  # 30MB
    UPLOAD_MAX_FILE_BYTES: int = Field(default=5 * 1024 * 1024)  # 5MB
    UPLOAD_MAX_FILE_COUNT: int = Field(default=500)
    UPLOAD_LOCK_TIMEOUT_SECONDS: int = Field(
        default=300,
        ge=1,
        description=(
            "Age at which a held upload lock is treated as stale and broken, "
            "so a process killed mid-upload cannot wedge ingestion forever."
        ),
    )
    UPLOAD_ALLOWED_EXTENSIONS: str = Field(
        default=(
            ".md,.markdown,.rst,.txt,.csv,.json,.yaml,.yml,.toml,"
            ".ini,.cfg,.xml,.html,.py,.js,.ts,.go,.java,.sh,.sql,.lock"
        ),
        description=(
            "Comma-separated, case-insensitive. Applies to individually "
            "uploaded files only -- archives are taken whole. Non-matching "
            "files are skipped, not fatal."
        ),
    )
    UPLOAD_CHECKSUM_REQUIRED: bool = Field(
        default=False,
        description=(
            "Reject an upload that declares no sha256: 'checksum' over the "
            "archive as sent, or a digest per individually uploaded file. "
            "Digests the caller does supply are always verified regardless "
            "of this setting; it only decides whether omitting them is an "
            "error."
        ),
    )

    # ── Model ─────────────────────────────────────────────────────────
    MAX_OUTPUT_TOKENS: int = Field(default=8192)
    CLAUDE_LOCATION: Optional[str] = Field(default=None)
    GEMINI_LOCATION: Optional[str] = Field(default=None)
    AGENT_INCLUDE_THOUGHTS: bool = Field(
        default=False,
        description=(
            "Ask capable Vertex models for a thinking trace. Off unless set. "
            "Claude then spends up to half of MAX_OUTPUT_TOKENS on thinking, "
            "capped by CLAUDE_THINKING_BUDGET_TOKENS, so the visible answer "
            "can be shorter. Gemini is asked for thoughts with no separate cap."
        ),
    )
    CLAUDE_THINKING_BUDGET_TOKENS: int = Field(
        default=4096,
        description=(
            "Most tokens Claude may spend on a thinking trace. "
            "The request uses the smaller of this and half of MAX_OUTPUT_TOKENS. "
            "Below 1024, thinking is left off."
        ),
    )

    # ── Safety Settings (Gemini / Vertex AI) ─────────────────────────
    SAFETY_DANGEROUS_CONTENT: SafetyThreshold = Field(default="BLOCK_ONLY_HIGH")
    SAFETY_HATE_SPEECH: SafetyThreshold = Field(default="BLOCK_ONLY_HIGH")
    SAFETY_HARASSMENT: SafetyThreshold = Field(default="BLOCK_ONLY_HIGH")
    SAFETY_SEXUALLY_EXPLICIT: SafetyThreshold = Field(default="BLOCK_ONLY_HIGH")

    # ── Repetition Loop Detection ───────────────────────────────────
    # Gemini occasionally enters a degenerate autoregressive loop, repeating
    # the same sentence/phrase dozens of times. These settings tune the
    # detector used by SafetyAwareRunnable to break/truncate such responses.
    REPETITION_LOOP_DETECTION_ENABLED: bool = Field(default=True)
    REPETITION_LOOP_MIN_UNIT_LEN: int = Field(
        default=20,
        description="Minimum length (chars) of the repeated unit to consider a loop.",
    )
    REPETITION_LOOP_MIN_REPEATS: int = Field(
        default=4,
        description="Minimum consecutive repeats of a unit to flag as a loop.",
    )

    # ── Database (PostgreSQL) ─────────────────────────────────────────
    POSTGRES_HOST: str = Field(default="pgvector")
    POSTGRES_PORT: int = Field(default=5432)
    POSTGRES_DB: str = Field(default="template_agent")
    POSTGRES_USER: str = Field(default="postgres")
    POSTGRES_PASSWORD: str = Field(default="postgres")

    # ── MongoDB ───────────────────────────────────────────────────────
    MONGODB_URI: Optional[str] = Field(default=None, repr=False)
    MONGODB_DB: str = Field(default="tokenusage")

    # ── Redis ─────────────────────────────────────────────────────────
    REDIS_URL: str = Field(default="redis://redis:6379/0")
    REDIS_BROKER_ENABLED: bool = Field(default=True)

    # ── Auth / SSO ────────────────────────────────────────────────────
    ENABLE_AUTH: bool = Field(default=True)
    SSO_ISSUER_URL: Optional[str] = Field(default=None)
    SSO_CLIENT_ID: Optional[str] = Field(default=None)
    SSO_CLIENT_SECRET: Optional[str] = Field(default=None)
    SSO_DEV_USERNAME: str = Field(default="John Doe")
    SSO_DEV_USER_ID: str = Field(default="dev-user")
    ENABLE_USER_ID_ENCRYPTION: bool = Field(default=False)

    # ── Environment ───────────────────────────────────────────────────
    ENVIRONMENT: str = Field(
        default="development",
        description="Runtime environment: development, production, staging. "
        "Production mode enforces auth, SSL verification, and PII scrubbing.",
    )

    @property
    def is_production(self) -> bool:
        """True when running in production environment."""
        return self.ENVIRONMENT.lower() == "production"

    # ── Observability (Langfuse) ──────────────────────────────────────
    LANGFUSE_PUBLIC_KEY: Optional[str] = Field(default=None)
    LANGFUSE_SECRET_KEY: Optional[str] = Field(default=None)
    LANGFUSE_BASE_URL: Optional[str] = Field(default=None)
    LANGFUSE_TRACING_ENVIRONMENT: str = Field(default="development")

    # ── OpenTelemetry ─────────────────────────────────────────────────
    ENABLE_OTEL_METRICS: bool = Field(default=False)
    ENABLE_OTEL_TRACES: bool = Field(default=False)
    OTEL_SERVICE_NAME: str = Field(default="template-agent")
    OTEL_EXPORTER_OTLP_ENDPOINT: Optional[str] = Field(
        default=None,
        description="OTLP gRPC metrics endpoint (OpenShift: otel-gateway:4327)",
    )
    OTEL_EXPORTER_OTLP_TRACES_ENDPOINT: Optional[str] = Field(
        default=None,
        description="OTLP gRPC traces endpoint (local/dev-loop: Jaeger :4317)",
    )
    OTEL_AUTH_TOKEN: Optional[str] = Field(default=None, repr=False)
    OTEL_METRIC_EXPORT_INTERVAL_MILLIS: int = Field(default=10000)

    # ── PII Middleware ────────────────────────────────────────────────────
    PII_HASH_KEY: Optional[str] = Field(default=None, repr=False)
    PII_TOKEN_MAP_TTL_DAYS: int = Field(default=7, ge=1, le=365)

    @field_validator(
        "OTEL_EXPORTER_OTLP_ENDPOINT",
        "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT",
        "OTEL_AUTH_TOKEN",
        "PII_HASH_KEY",
        "CLAUDE_LOCATION",
        "GEMINI_LOCATION",
        "GOOGLE_CLOUD_LOCATION",
        mode="before",
    )
    @classmethod
    def _empty_str_to_none(cls, v: object) -> object:
        if isinstance(v, str) and not v.strip():
            return None
        return v

    def resolved_otel_traces_endpoint(self) -> str | None:
        """Return the configured OTLP traces exporter endpoint."""
        return self.OTEL_EXPORTER_OTLP_TRACES_ENDPOINT

    def otel_traces_active(self) -> bool:
        """Return True when trace export is enabled and an endpoint is configured."""
        return bool(self.ENABLE_OTEL_TRACES and self.resolved_otel_traces_endpoint())

    # ── Google Cloud ──────────────────────────────────────────────────
    GOOGLE_APPLICATION_CREDENTIALS_CONTENT: Optional[str] = Field(default=None)
    GOOGLE_CLOUD_PROJECT: Optional[str] = Field(default=None)
    GOOGLE_CLOUD_LOCATION: Optional[str] = Field(
        default=None,
        description="Global Google Cloud location fallback. "
        "Provider-specific defaults (GEMINI_LOCATION, CLAUDE_LOCATION) take precedence.",
    )

    # ── vLLM / OpenAI-compatible ─────────────────────────────────────
    VLLM_BASE_URL: Optional[str] = Field(default=None)
    VLLM_API_KEY: str = Field(default="EMPTY")

    # ── Granite Guardian guardrails ───────────────────────────────────
    # Guardrails are active when GUARDIAN_API_BASE is set.
    # Model and behavior config live in config/agent/runtime/guardrails.yaml.
    GUARDIAN_API_BASE: Optional[str] = Field(default=None)
    GUARDIAN_API_KEY: str = Field(default="EMPTY")
    GUARDIAN_SSL_VERIFY: bool = Field(default=True)

    # ── Cache ─────────────────────────────────────────────────────────
    CACHE_ENABLED: bool = Field(default=True)

    # ── Personalization ──────────────────────────────────────────────
    MEMORY_ENABLED: bool = Field(default=True)
    # ── Middleware ────────────────────────────────────────────────────
    MIDDLEWARE_ENABLED: bool = Field(default=True)

    # ── CLI ───────────────────────────────────────────────────────────
    ENABLE_CLI: bool = Field(default=True)

    # ── Headless invoke / auto-approve ────────────────────────────────
    # POST /invoke is off by default: it lets callers auto-approve HITL
    # tool calls without a human, so agents must opt in.
    HEADLESS_INVOKE_ENABLED: bool = Field(default=False)
    # Agent-level auto-approve policy; callers can only narrow it.
    HEADLESS_APPROVE_MODE: Literal["all", "allowlist", "none"] = Field(default="all")
    # Comma-separated tool names used when HEADLESS_APPROVE_MODE=allowlist.
    HEADLESS_APPROVE_TOOLS: str = Field(default="")
    HEADLESS_MAX_APPROVALS: int = Field(default=100, ge=1, le=1000)
    HEADLESS_TIMEOUT_SECONDS: int = Field(default=300, ge=10, le=3600)
    HEADLESS_POLL_INTERVAL_SECONDS: float = Field(default=5.0, gt=0, le=30)

    # ── Lifecycle Persistence ─────────────────────────────────────────
    LIFECYCLE_PERSISTENCE_ENABLED: bool = Field(default=True)
    LIFECYCLE_LEASE_SECONDS: int = Field(default=300)
    LIFECYCLE_MAX_RESUME_BATCH: int = Field(default=10)
    LIFECYCLE_RESUME_ON_STARTUP: bool = Field(default=True)

    # ── OPA (Authorization) ───────────────────────────────────────────
    # None = not set; agent.yaml opa: section is the source of truth.
    # Set env var to override YAML for that field only.
    OPA_ENABLED: Optional[bool] = Field(default=None)
    OPA_URL: Optional[str] = Field(default=None)
    OPA_TIMEOUT: Optional[float] = Field(default=None, gt=0)
    OPA_MAX_RETRIES: Optional[int] = Field(default=None, ge=0)

    # ── Platform ──────────────────────────────────────────────────────
    DEPLOYED_AGENT_NAME: str = Field(default="")
    DEPLOYED_AGENT_ORG: str = Field(default="")
    PLATFORM_AUDIT_ENABLED: bool = Field(default=True)
    PLATFORM_AUDIT_BUFFER_MAX: int = Field(default=1000, ge=1, le=100_000)

    # ── FLAG TO SWITCH TO RELOAD FROM DISK ────────────────────────────
    CONFIG_AUTO_RELOAD: bool = Field(default=True)

    # ── MCP OAuth ─────────────────────────────────────────────────────
    MCP_TOKEN_ENCRYPTION_KEY: Optional[str] = Field(default=None)
    MCP_TOKEN_ENCRYPTION_KEY_PREVIOUS: Optional[str] = Field(default=None)
    MCP_DCR_ENABLED: bool = Field(default=True)
    ENABLE_DCR_REREGISTER_API: bool = Field(default=False)
    AGENT_PUBLIC_BASE_URL: Optional[str] = Field(default=None)
    UI_ORIGIN: Optional[str] = Field(
        default=None,
        description="Origin of the frontend UI (e.g. http://localhost:5173). "
        "Used as postMessage target in OAuth callback. "
        "Falls back to AGENT_PUBLIC_BASE_URL if not set.",
    )

    # ── Scheduled runs (service accounts) ─────────────────────────────
    SCHEDULE_VAULT_PATH: str = Field(
        default="",
        description="local: folder (default .vault). hashicorp: path prefix "
        "inside the KV mount (default <org>/<agent>/sa).",
    )
    SCHEDULE_DEVELOPER_ROLES: str = Field(
        default="owners,admins,builders",
        description="LDAP roles that may add service accounts and schedule workflows.",
    )
    SCHEDULE_VAULT_TOKEN: Optional[str] = Field(
        default=None,
        repr=False,
        description="local: folder token. hashicorp: AppRole secret_id when "
        "SCHEDULE_VAULT_ROLE_ID is set, else a static Vault token.",
    )
    SCHEDULE_VAULT_BACKEND: str = Field(
        default="local",
        description="Where SA ciphertext is stored: 'local' (folder) or 'hashicorp' (Vault KV v2).",
    )
    SCHEDULE_VAULT_ADDR: str = Field(default="")
    SCHEDULE_VAULT_KV_MOUNT: str = Field(default="secret")
    SCHEDULE_VAULT_K8S_ROLE: str = Field(default="")
    SCHEDULE_VAULT_K8S_AUTH_MOUNT: str = Field(default="kubernetes")
    SCHEDULE_VAULT_ROLE_ID: str = Field(
        default="",
        description="Vault AppRole role_id; its secret_id goes in "
        "SCHEDULE_VAULT_TOKEN. Takes precedence over Kubernetes auth.",
    )
    SCHEDULE_VAULT_APPROLE_MOUNT: str = Field(default="approle")
    SCHEDULE_VAULT_NAMESPACE: str = Field(default="")
    SCHEDULE_VAULT_TLS_VERIFY: bool = Field(default=True)
    SA_CREDENTIAL_ENCRYPTION_KEY: Optional[str] = Field(
        default=None,
        description="Fernet key for SA credentials. Keep separate from MCP keys.",
        repr=False,
    )
    SA_CREDENTIAL_ENCRYPTION_KEY_PREVIOUS: Optional[str] = Field(
        default=None, repr=False
    )

    # ── Derived ───────────────────────────────────────────────────────

    @property
    def agent_deployment_id(self) -> str:
        """Unique identity for this agent deployment, used as DCR/token key.

        Combines org + agent name when deployed via agent-engine.
        Falls back to the generic config name for local dev.
        """
        if self.DEPLOYED_AGENT_ORG and self.DEPLOYED_AGENT_NAME:
            return f"{self.DEPLOYED_AGENT_ORG}/{self.DEPLOYED_AGENT_NAME}"
        if self.DEPLOYED_AGENT_NAME:
            return self.DEPLOYED_AGENT_NAME
        from deep_agent.src.agent.config import agent_config

        return agent_config.get_name()

    @property
    def resolved_public_base_url(self) -> str:
        """Public base URL for MCP OAuth connect/callback endpoints."""
        if self.AGENT_PUBLIC_BASE_URL:
            return self.AGENT_PUBLIC_BASE_URL.rstrip("/")
        return f"http://localhost:{self.AGENT_PORT}"

    @property
    def is_dev_public_url(self) -> bool:
        """True when the public base URL is an allowed local HTTP dev endpoint."""
        parsed = urlparse(self.resolved_public_base_url)
        hostname = parsed.hostname or ""
        return parsed.scheme == "http" and (
            hostname in _DEV_PUBLIC_HOSTS or hostname.endswith(".localhost")
        )

    @property
    def resolved_ui_origin(self) -> str | None:
        """Origin for postMessage in OAuth callback HTML.

        Returns the configured UI_ORIGIN, or falls back to
        AGENT_PUBLIC_BASE_URL. Returns None only when neither is set
        (callback HTML will use '*' as last resort).
        """
        if self.UI_ORIGIN:
            return self.UI_ORIGIN.rstrip("/")
        if self.AGENT_PUBLIC_BASE_URL:
            parsed = urlparse(self.AGENT_PUBLIC_BASE_URL)
            return f"{parsed.scheme}://{parsed.netloc}"
        return None

    @property
    def oauth_callback_url(self) -> str:
        """Canonical OAuth redirect URI derived from AGENT_PUBLIC_BASE_URL."""
        return f"{self.resolved_public_base_url}/mcp/oauth/callback"

    @property
    def database_uri(self) -> str:
        """Build PostgreSQL connection URI from component settings."""
        return (
            f"postgresql://{self.POSTGRES_USER}:{self.POSTGRES_PASSWORD}"
            f"@{self.POSTGRES_HOST}:{self.POSTGRES_PORT}/{self.POSTGRES_DB}"
        )


def validate_config(settings: Settings) -> None:
    """Validate port range, log level, and production constraints."""
    if not (1024 <= settings.AGENT_PORT <= 65535):
        raise AppException(
            f"AGENT_PORT must be between 1024 and 65535, got {settings.AGENT_PORT}",
            ErrorCodes.CONFIGURATION_VALIDATION_ERROR,
        )

    valid_log_levels = ["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]
    if settings.PYTHON_LOG_LEVEL.upper() not in valid_log_levels:
        raise AppException(
            f"PYTHON_LOG_LEVEL must be one of {valid_log_levels}, got {settings.PYTHON_LOG_LEVEL}",
            ErrorCodes.CONFIGURATION_VALIDATION_ERROR,
        )

    if settings.AGENT_PUBLIC_BASE_URL and not settings.is_dev_public_url:
        parsed = urlparse(settings.AGENT_PUBLIC_BASE_URL)
        if parsed.scheme != "https":
            raise AppException(
                "AGENT_PUBLIC_BASE_URL must use https:// in production "
                "(http:// is permitted only for localhost, *.localhost, 127.0.0.1, or ::1)",
                ErrorCodes.CONFIGURATION_VALIDATION_ERROR,
            )

    # Production-specific validations
    if settings.is_production:
        # Enforce auth in production
        if not settings.ENABLE_AUTH:
            raise AppException(
                "ENABLE_AUTH must be true in production. "
                "Configure SSO_ISSUER_URL, SSO_CLIENT_ID, and SSO_CLIENT_SECRET.",
                ErrorCodes.CONFIGURATION_VALIDATION_ERROR,
            )

        # Enforce HTTPS for public URL in production
        if settings.AGENT_PUBLIC_BASE_URL and settings.is_dev_public_url:
            raise AppException(
                "AGENT_PUBLIC_BASE_URL cannot use http://localhost in production. "
                "Configure a valid https:// URL.",
                ErrorCodes.CONFIGURATION_VALIDATION_ERROR,
            )


settings = Settings()
