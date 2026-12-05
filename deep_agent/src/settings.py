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

    # ── OpenShell code sandbox ────────────────────────────────────────
    # Unset OPENSHELL_ENDPOINT disables the sandbox entirely: the agent
    # keeps its checkpointed filesystem and simply offers no `execute`.
    OPENSHELL_ENDPOINT: Optional[str] = Field(default=None)
    OPENSHELL_WORKSPACE: str = Field(default="default")
    OPENSHELL_CLIENT_ID: Optional[str] = Field(default=None)
    OPENSHELL_CLIENT_SECRET: Optional[str] = Field(default=None)
    OPENSHELL_ISSUER: Optional[str] = Field(default=None)
    OPENSHELL_AUDIENCE: str = Field(default="openshell-cli")
    # Space-separated OAuth scopes, when the issuer requires them.
    OPENSHELL_SCOPES: Optional[str] = Field(default=None)
    # Transport security for the gateway's gRPC channel. On by default and
    # with no paths set, the OS trust store is used -- right for a gateway
    # behind a public or cluster CA. The SDK itself refuses OAuth client
    # credentials over a plaintext channel to a non-loopback endpoint,
    # since the bearer would cross the network in the clear.
    OPENSHELL_TLS_ENABLED: bool = Field(default=True)
    OPENSHELL_TLS_CA_PATH: Optional[str] = Field(default=None)
    OPENSHELL_TLS_CERT_PATH: Optional[str] = Field(default=None)
    OPENSHELL_TLS_KEY_PATH: Optional[str] = Field(default=None)
    # Skip certificate verification when fetching tokens from the OIDC
    # issuer. Separate from the gateway channel above, and for a
    # self-signed dev issuer only.
    OPENSHELL_OIDC_INSECURE: bool = Field(default=False)
    OPENSHELL_NAME: str = Field(default="template-agent")
    OPENSHELL_RUNTIME: Literal["python", "node", "go"] = Field(default="python")
    OPENSHELL_IMAGE_PYTHON: str = Field(
        default="registry.access.redhat.com/hi/python:3.14-builder"
    )
    OPENSHELL_IMAGE_NODE: str = Field(
        default="registry.access.redhat.com/hi/nodejs:22-builder"
    )
    OPENSHELL_IMAGE_GO: str = Field(
        default="registry.access.redhat.com/hi/go:1.25.10-builder"
    )
    OPENSHELL_READY_TIMEOUT: float = Field(default=180.0, gt=0)
    OPENSHELL_EXEC_TIMEOUT: int = Field(default=120, gt=0)
    OPENSHELL_DELETE_TIMEOUT: float = Field(default=90.0, gt=0)
    # One sandbox per (owner, runtime). "thread" gives every conversation
    # its own filesystem; "user" shares one across a user's conversations,
    # trading isolation for far fewer pods. Never shared across users.
    OPENSHELL_SESSION_SCOPE: Literal["thread", "user"] = Field(default="thread")
    # Allow a single process-wide sandbox when no caller identity can be
    # resolved. Single-user local development only — in a served
    # deployment this would hand every caller the same filesystem.
    OPENSHELL_ALLOW_SHARED_SANDBOX: bool = Field(default=False)
    OPENSHELL_SESSION_IDLE_TTL: int = Field(default=1800, gt=0)
    OPENSHELL_MAX_SESSIONS: int = Field(default=50, ge=1)
    OPENSHELL_REAPER_INTERVAL: float = Field(default=60.0, gt=0)
    # Where FilesystemMiddleware offloads large tool results and evicted
    # messages. Must stay off the sandbox: a reset would otherwise discard
    # conversation history the model still needs to rehydrate.
    SANDBOX_ARTIFACTS_ROOT: str = Field(default="/artifacts/")

    @field_validator("SANDBOX_ARTIFACTS_ROOT")
    @classmethod
    def _artifacts_root_is_a_route(cls, v: str) -> str:
        """Require both slashes: CompositeBackend matches routes by prefix."""
        if not v.startswith("/") or not v.endswith("/") or v == "/":
            raise ValueError(
                "SANDBOX_ARTIFACTS_ROOT must be an absolute directory route "
                f"like '/artifacts/', got {v!r}"
            )
        return v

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
    def agent_public_base_url(self) -> str:
        """Public base URL for MCP OAuth connect/callback endpoints."""
        if self.AGENT_PUBLIC_BASE_URL:
            return self.AGENT_PUBLIC_BASE_URL.rstrip("/")
        return f"http://localhost:{self.AGENT_PORT}"

    @property
    def is_dev_public_url(self) -> bool:
        """True when the public base URL is an allowed local HTTP dev endpoint."""
        parsed = urlparse(self.agent_public_base_url)
        hostname = parsed.hostname or ""
        return parsed.scheme == "http" and (
            hostname in _DEV_PUBLIC_HOSTS or hostname.endswith(".localhost")
        )

    @property
    def ui_origin(self) -> str | None:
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
        return f"{self.agent_public_base_url}/mcp/oauth/callback"

    @property
    def database_uri(self) -> str:
        """Build PostgreSQL connection URI from component settings."""
        return (
            f"postgresql://{self.POSTGRES_USER}:{self.POSTGRES_PASSWORD}"
            f"@{self.POSTGRES_HOST}:{self.POSTGRES_PORT}/{self.POSTGRES_DB}"
        )


def _is_loopback_endpoint(endpoint: str | None) -> bool:
    """Whether a `host:port` gRPC endpoint points at this machine.

    Mirrors the OpenShell SDK's own check, which is what decides whether a
    plaintext channel is allowed to carry OAuth credentials.
    """
    if not endpoint:
        return False
    host = endpoint.rsplit(":", 1)[0].strip("[]") if ":" in endpoint else endpoint
    return host in _DEV_PUBLIC_HOSTS or host == "localhost"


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

    # A half-configured gateway fails at the first tool call rather than at
    # startup, so catch it here instead.
    if settings.OPENSHELL_ENDPOINT:
        missing = [
            name
            for name in (
                "OPENSHELL_CLIENT_ID",
                "OPENSHELL_CLIENT_SECRET",
                "OPENSHELL_ISSUER",
            )
            if not getattr(settings, name)
        ]
        if missing:
            raise AppException(
                "OPENSHELL_ENDPOINT is set, so the sandbox needs a machine "
                f"identity too; missing: {', '.join(missing)}",
                ErrorCodes.CONFIGURATION_VALIDATION_ERROR,
            )

        if bool(settings.OPENSHELL_TLS_CERT_PATH) != bool(
            settings.OPENSHELL_TLS_KEY_PATH
        ):
            raise AppException(
                "OPENSHELL_TLS_CERT_PATH and OPENSHELL_TLS_KEY_PATH must be "
                "set together (client identity needs both halves)",
                ErrorCodes.CONFIGURATION_VALIDATION_ERROR,
            )

        # The SDK rejects this itself, but only at the first tool call, and
        # by then the agent is serving traffic it cannot run code for.
        if not settings.OPENSHELL_TLS_ENABLED and not _is_loopback_endpoint(
            settings.OPENSHELL_ENDPOINT
        ):
            raise AppException(
                "OPENSHELL_TLS_ENABLED=false is only allowed for a loopback "
                f"gateway; {settings.OPENSHELL_ENDPOINT} would send the OAuth "
                "bearer token over the network in cleartext",
                ErrorCodes.CONFIGURATION_VALIDATION_ERROR,
            )

    # Production-specific validations
    if settings.is_production:
        # A shared sandbox hands every caller the same filesystem.
        if settings.OPENSHELL_ENDPOINT and settings.OPENSHELL_ALLOW_SHARED_SANDBOX:
            raise AppException(
                "OPENSHELL_ALLOW_SHARED_SANDBOX cannot be true in production: "
                "unidentified callers would share one sandbox filesystem.",
                ErrorCodes.CONFIGURATION_VALIDATION_ERROR,
            )

        if settings.OPENSHELL_ENDPOINT and settings.OPENSHELL_OIDC_INSECURE:
            raise AppException(
                "OPENSHELL_OIDC_INSECURE cannot be true in production: the "
                "client secret would be sent to an unverified token endpoint.",
                ErrorCodes.CONFIGURATION_VALIDATION_ERROR,
            )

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
