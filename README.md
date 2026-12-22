# Template Agent

[![Python 3.13+](https://img.shields.io/badge/python-3.13,3.14-blue.svg)](https://www.python.org/downloads/)
[![Tests](https://github.com/redhat-data-and-ai/template-agent/actions/workflows/test.yml/badge.svg)](https://github.com/redhat-data-and-ai/template-agent/actions/workflows/test.yml)
[![CodeQL](https://github.com/redhat-data-and-ai/template-agent/actions/workflows/codeql.yml/badge.svg)](https://github.com/redhat-data-and-ai/template-agent/actions/workflows/codeql.yml)
[![OpenSSF Scorecard](https://api.securityscorecards.dev/projects/github.com/redhat-data-and-ai/template-agent/badge)](https://securityscorecards.dev/viewer/?uri=github.com/redhat-data-and-ai/template-agent)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)

A template for building [Deep Agents](https://github.com/langchain-ai/deepagents) with the [LangGraph](https://langchain-ai.github.io/langgraph/) framework via the Aegra CLI. Includes orchestrator + subagents, MCP tool integration, conversation persistence, Langfuse tracing, and OpenTelemetry metrics.

## Features

**Agent capabilities:**
- Orchestrator with analyst and publisher subagents
- Skills: `client-intake`, `bmi-report`, `email-formatter`
- MCP auth modes: SSO pass-through, OAuth, and DCR
- MCP Apps host APIs (`resources/read` + app `tools/call`) for interactive `ui://` UIs in Template UI

**Infrastructure:**
- Aegra dev server with Redis-backed SSE streaming
- PostgreSQL checkpoints, memory, and feedback storage
- LDAP-based access control with group-to-role mappings defined in PROMPT.md
- Eval and dataset APIs gated by LDAP role — see [`eval-runner/docs/`](./eval-runner/docs/) for eval documentation
- Config-as-code in `config/agent/` (no Python edits for most changes)
- Container-ready with Red Hat UBI; OpenShift and Kind deployment overlays

## Quick Start

**Prerequisites:** Python 3.13+, [uv](https://docs.astral.sh/uv/), [Podman](https://podman.io/), Google Vertex AI credentials

```bash
git clone https://github.com/redhat-data-and-ai/template-agent.git
cd template-agent
make install     # creates venv, installs deps + pre-commit hooks
make local       # pgvector + redis in compose; agent on host → :5002
```

Need workflows and schedules? Add `TEMPORAL=on` to start a local Temporal server and Web UI as well. It's off by default. See [Local Temporal (optional)](#local-temporal-optional).

`make install` sets up pre-commit hooks (`gitleaks` and `detect-private-key`). Also enable [GitHub Secret Scanning](https://docs.github.com/en/code-security/concepts/secret-security/secret-scanning) and [Push Protection](https://docs.github.com/en/code-security/concepts/secret-security/push-protection) on the repository for defense in depth.

Verify in another terminal:

```bash
curl http://localhost:5002/health
```

Copy `.env.example` to `.env` before first run (or let `make local` create it) and set `GOOGLE_APPLICATION_CREDENTIALS_CONTENT`.

**MCP and UI are separate repos** — this project runs the agent and its dependencies (Postgres, Redis) only. Clone and run [template-mcp-server](https://github.com/redhat-data-and-ai/template-mcp-server) and [template-ui](https://github.com/redhat-data-and-ai/template-ui) when needed.

### Local Temporal (optional)

The workflow features (Temporal worker, schedules, workflow API) need a Temporal server. The agent turns them on only when `TEMPORAL_HOST` is set. Without it, the agent logs `temporal_worker_disabled` and everything else works as usual.

**Temporal is opt-in.** A plain `make local` or `make container` does not start it. To run a local Temporal server and its Web UI, add `TEMPORAL=on`:

```bash
make local TEMPORAL=on       # agent on host; uses TEMPORAL_HOST=localhost:7233
make container TEMPORAL=on   # agent in a container; uses TEMPORAL_HOST=temporal:7233
```

`TEMPORAL` accepts `on`/`off`, `1`/`0`, `true`/`false` and `yes`/`no`. Any other value stops with an error.

| What | Where |
|---|---|
| Temporal gRPC (for SDKs and the `temporal` CLI) | `localhost:7233` (not HTTP) |
| Temporal Web UI | http://localhost:8233 |
| Namespace / task queue | `default` / `durable-workflows` |

What `TEMPORAL=on` does:

- Starts two extra containers from the `temporal` compose profile: `temporal` (`temporalio/auto-setup`) and `temporal-ui` (`temporalio/ui`).
- `make local TEMPORAL=on` waits up to 120s for the server to be healthy before it starts the agent. On the first run it also creates the schema. If the server isn't healthy in time, it prints the last 30 lines of the server log and stops.
- Sets `TEMPORAL_HOST` for the agent, unless you have already set it (see below).

**Where the data lives.** Temporal stores its state in the same pgvector Postgres the agent uses, in two extra databases, `temporal` and `temporal_visibility`. No extra volume is created. Schedules and workflow history survive `make local-down` and restarts. `make clean` deletes the pgvector volume, so it **wipes all Temporal state** as well.

**Stopping.** `make local-down`, `make container-down` and `make clean` also stop and remove the Temporal containers when they exist.

**Using a different Temporal server.** Set `TEMPORAL_HOST` to its gRPC address in `.env` or your shell. You don't need `TEMPORAL=on`:

```bash
TEMPORAL_HOST=temporal.example.com:7233 make local
```

A `TEMPORAL_HOST` you set always wins. If you also pass `TEMPORAL=on`, the local containers still start, but the agent uses your server and `make` prints a note saying so. With `make container`, the address must be reachable from inside the agent container. For a server on your machine, use `host.containers.internal:7233`, not `localhost`.

For a secured server, also set the following (all documented in [`.env.example`](./.env.example)):

- `TEMPORAL_TLS=true` for TLS.
- `TEMPORAL_SERVER_CLIENT_ID` / `TEMPORAL_SERVER_CLIENT_SECRET` if the server requires a JWT. The token is fetched from `TEMPORAL_AUTH_TOKEN_URL`.
- `TEMPORAL_NAMESPACE` if you don't use `default`.

Leave all of these unset for the local server. It runs without TLS or auth.

**Port clash.** The local server binds host ports 7233 and 8233. If something else already holds them, `make local TEMPORAL=on` stops with an error before it starts anything. A common cause is a Kubernetes dev cluster that publishes its own Temporal on the same ports. Stop that, or use it instead with `TEMPORAL_HOST=localhost:7233 make local`.

**Known limitation in `make container`.** `compose.yaml` hardcodes `ENABLE_AUTH=true` for the agent container. With no identity provider configured:

- the workflow API needs a bearer token;
- scheduled runs that the worker triggers may fail with 401, because the worker has no service account (`TEMPORAL_AUTH_*`) to log in with.

`make local TEMPORAL=on` uses `ENABLE_AUTH=false` from `.env.example` and is the path that works end to end without auth. To use container mode, configure your IdP with `SSO_*` and the worker's service account with `TEMPORAL_AUTH_*` (see `.env.example`).

## API

The agent exposes the standard **LangGraph API** (assistant ID: `agent`, defined in `aegra.json`) plus custom routes on the Aegra HTTP app.

### LangGraph API

| Endpoint | Method | Description |
|---|---|---|
| `/ok` | GET | Server health |
| `/assistants/{assistant_id}` | GET | Assistant metadata |
| `/threads` | POST | Create conversation thread |
| `/threads/{thread_id}` | GET | Get thread state |
| `/threads/{thread_id}/runs` | POST | Run agent (sync) |
| `/threads/{thread_id}/runs/stream` | POST | Run agent (SSE stream) |

```bash
# Create a thread
curl -X POST http://localhost:5002/threads \
  -H "Content-Type: application/json" \
  -d '{}'

# Stream a message (replace THREAD_ID)
curl -N -X POST "http://localhost:5002/threads/THREAD_ID/runs/stream" \
  -H "Content-Type: application/json" \
  -d '{
    "assistant_id": "agent",
    "input": {"messages": [{"role": "human", "content": "Hello"}]},
    "stream_mode": "updates"
  }'
```

### Custom routes

| Endpoint | Method | Description |
|---|---|---|
| `/health` | GET | Health check (also `/healthz`, `/readyz`, `/livez`) |
| `/info` | GET | Agent name and OAuth/DCR MCP server list |
| `/feedback` | POST | Record user feedback (Langfuse + Postgres) |
| `/feedback/{thread_id}` | GET | List feedback for a thread |
| `/threads/{thread_id}/token-usage` | GET | Cumulative token usage for a thread |
| `/mcp/{name}/connect` | POST | Start OAuth/DCR flow for an MCP server |
| `/mcp/oauth/callback` | GET | OAuth redirect handler |
| `/mcp/{name}/status` | GET | MCP connection status for current user |
| `/mcp/{name}/resources/read` | POST | MCP Apps: read a `ui://` resource |
| `/mcp/{name}/tools/call` | POST | MCP Apps: app-initiated tool call |

Use [template-ui](https://github.com/redhat-data-and-ai/template-ui) for a full chat experience against this API.

## Configuration

Configuration is split between **secrets/endpoints** (`.env`) and **operational settings** (`config/agent/runtime/agent.yaml`).

### Environment variables (`.env`)

| Variable | Default | Description |
|---|---|---|
| `POSTGRES_HOST` | `localhost` | Postgres host (`pgvector` in compose) |
| `POSTGRES_PORT` | `5432` | Postgres port |
| `POSTGRES_DB` | `template_agent` | Database name |
| `POSTGRES_USER` | `postgres` | Database user |
| `POSTGRES_PASSWORD` | `postgres` | Database password |
| `REDIS_URL` | `redis://localhost:6379/0` | Redis URL (required for OAuth/DCR MCPs and for scheduled runs) |
| `REDIS_BROKER_ENABLED` | `true` | Enable Redis-backed SSE broker |
| `GOOGLE_APPLICATION_CREDENTIALS_CONTENT` | — | Inline service account JSON (used when set; ADC is the fallback) |
| `GOOGLE_APPLICATION_CREDENTIALS` | — | Path to ADC file (used when CONTENT is unset; set automatically in discover-agent-deploy compose) |
| `ENABLE_AUTH` | `false` in `.env.example` | SSO/OIDC authentication |
| `SSO_ISSUER_URL` | — | OIDC issuer (Keycloak, Okta, etc.) |
| `SSO_CLIENT_ID` | — | OIDC client ID |
| `SSO_CLIENT_SECRET` | — | OIDC client secret |
| `LDAP_URL` | — | LDAP server URL (e.g. `ldaps://ldap.example.com`). Required when PROMPT.md has groups |
| `LDAP_BASE_UID` | — | Service account uid for LDAP bind |
| `LDAP_PASSWORD` | — | Service account password |
| `LDAP_GROUP_SEARCH_BASE` | `ou=adhoc,ou=managedGroups,<baseDn>` | Override group search subtree |
| `LDAP_TLS_VERIFY` | `true` | Validate LDAP server TLS certificate |
| `LDAP_CACHE_TTL_SECONDS` | `300` | Redis cache TTL for LDAP membership lookups |
| `LANGFUSE_PUBLIC_KEY` | — | Langfuse public key (optional) |
| `LANGFUSE_SECRET_KEY` | — | Langfuse secret key (optional) |
| `LANGFUSE_BASE_URL` | — | Langfuse host (optional) |
| `LANGFUSE_TRACING_ENVIRONMENT` | `development` | Langfuse environment label |
| `MCP_TOKEN_ENCRYPTION_KEY` | — | Fernet key for OAuth/DCR token encryption; also encrypts scheduled-run handoff tickets in Redis (required for scheduled runs) |
| `MCP_TOKEN_ENCRYPTION_KEY_PREVIOUS` | — | Previous key during rotation (decrypt-only) |
| `AGENT_PUBLIC_BASE_URL` | `http://localhost:5002` | Public agent URL for OAuth callbacks |
| `CUSTOM_CA_FILE` | — | Host path to a PEM file with custom CA certs (compose only) |
| `SSL_KEYFILE` | — | TLS private key path (optional) |
| `SSL_CERTFILE` | — | TLS certificate path (optional) |
| `OPA_ENABLED` | `true` (agent.yaml) | Enable/disable OPA authorization middleware |
| `OPA_URL` | `http://opa:8181/v1/data/agent/authz` | OPA policy decision endpoint |
| `OPA_TIMEOUT` | `2.0` | OPA request timeout in seconds (fails open on timeout) |
| `OPA_MAX_RETRIES` | `3` | Max model retries when output is blocked by OPA |
| `OPA_POLICY_GIT_REPO` | — | Git repo URL for remote policy hot-reload |
| `OPA_POLICY_GIT_BRANCH` | `main` | Git branch for remote policies |
| `OPA_POLICY_GIT_SUBDIR` | — | Subdirectory within the policy repo (sparse checkout) |
| `OPA_POLICY_GIT_AUTH_USER` | — | Git username for private policy repos |
| `OPA_POLICY_GIT_AUTH_TOKEN` | — | Git token/password for private policy repos |
| `OPA_POLICY_GIT_SSL_VERIFY` | `true` | Verify SSL certificates during git operations |
| `OPA_POLL_INTERVAL` | `2` | Seconds between policy hot-reload polls |
| `TEMPORAL_HOST` | — | Temporal gRPC address; workflows are off when unset. Set for you by `make local/container TEMPORAL=on` ([details](#local-temporal-optional)) |
| `TEMPORAL_NAMESPACE` | `default` | Temporal namespace |
| `TEMPORAL_TASK_QUEUE` | `durable-workflows` | Base task queue name. The worker polls `<base>:<org>:<agent>`, so it only runs its own agent's schedules |
| `TEMPORAL_TLS` | `false` | TLS for the Temporal gRPC connection |
| `TEMPORAL_SERVER_CLIENT_ID` / `_SECRET` | — | JWT client for a secured Temporal server (unset locally) |
| `TEMPORAL_AUTH_*` | — | Worker service account for outbound calls to the agent (not `SSO_*`); see `.env.example` |

### Scheduled runs: what they need

Scheduled runs work with any number of agent pods and worker processes. They need:

| Need | Why |
|---|---|
| **Redis** (`REDIS_URL`), reachable from every pod | The Worker hands the run's user (owner + service-account tokens) to the agent through a short-lived ticket stored in Redis, so any process can pick it up. The key is a hash of the ticket and the value is encrypted; it is deleted when the call ends (5 min at most). |
| **`MCP_TOKEN_ENCRYPTION_KEY`**, the same on every pod | Encrypts that Redis value, as it already does for MCP tokens. |
| **A shared vault** when running more than one pod: `SCHEDULE_VAULT_BACKEND=hashicorp` | Service-account credentials are the only thing kept in the vault. The `local` backend keeps them on one pod's disk, so other pods can't find them; the Worker logs a warning at startup when `local` is used. |

If Redis or the key is unavailable, runs fail and are retried; schedules are not paused. Schedules are paused only when the owner has lost access or the service account is removed or rejected.

### Upgrading: schedules created before owner-only scheduling

Schedules are now owned by a user, run with a registered service account, and
run on the agent's own task queue (`<TEMPORAL_TASK_QUEUE>:<org>:<agent>`).
Schedules created by earlier versions have none of these:

- they are on the bare `TEMPORAL_TASK_QUEUE`, which no Worker polls any more, so they **never run**;
- they have no agent memo or owner, so the API can't **list, update, pause, resume or delete** them.

They can't be moved automatically, because there is no safe way to decide who
owns them or which service account they should use. Retire them instead, in
this order:

1. **Before deploying**, list the old schedules and note any you want to keep (prompt, cron, settings):
   ```bash
   temporal schedule list --namespace "$TEMPORAL_NAMESPACE" | grep sched-
   temporal schedule describe --namespace "$TEMPORAL_NAMESPACE" --schedule-id sched-<name>
   ```
2. **Delete them** one by one with the Temporal CLI. Don't use the old `POST /api/workflows/delete-all`: in earlier versions it deletes every schedule in the namespace, including other agents'.
   ```bash
   temporal schedule delete --namespace "$TEMPORAL_NAMESPACE" --schedule-id sched-<name>
   ```
3. **Deploy** the new version.
4. **Recreate** the schedules you kept: each owner registers a service account (`POST /api/schedules/service-accounts`) and creates the schedule (`POST /api/workflows`).

New IDs look like `sched-<org>:<agent>:<username>:<name>`, so an old ID
(`sched-<name>`, no `:`) is always one created by an earlier version.

See [`.env.example`](./.env.example) for the full list including OpenTelemetry and MongoDB token-usage settings.

Runtime settings (cache, memory, providers, middleware, agent identity) live in [`config/agent/runtime/agent.yaml`](./config/agent/runtime/agent.yaml).

## OPA (Authorization)

An [Open Policy Agent](https://www.openpolicyagent.org/) sidecar enforces authorization policies on every LLM response, tool result, and conversation trajectory. It starts automatically with `make local` and is included in the default `compose.yaml`.

The `opa:` section in `agent.yaml` and the `OPA_*` environment variables above configure the agent-side client. Local policies live in `config/agent/compliance/policies/` and can be augmented from a remote git repository with automatic hot-reload.

See **[`opa/README.md`](./opa/README.md)** for a full explanation of how the middleware, service, config, and OPA container work together.

## LDAP Access Control

Role-based access control driven by LDAP group membership. Group-to-role mappings are defined in [`config/agent/PROMPT.md`](./config/agent/PROMPT.md) YAML front matter — no code changes needed to add or remove groups.

### Role hierarchy

| Role | Priority | Chat | Eval / Dataset |
|---|---|---|---|
| `owners` | 4 | Yes | Yes |
| `admins` | 3 | Yes | Yes |
| `builders` | 2 | Yes | Yes |
| `users` | 1 | Yes | No (403) |
| `denied` | — | No (403) | No (403) |

When a user belongs to multiple groups, the highest-priority role wins.

### PROMPT.md configuration

Groups and accessibility are set in the YAML front matter of `config/agent/PROMPT.md`:

```yaml
---
accessibility: public
groups:
  - role: owners
    group: template-owner
  - role: admins
    group: team-admins
  - role: builders
    group: team-builders
  - role: users
    group: team-users
---
```

### Behavior matrix

| Scenario | Chat (`/threads/*`, `/runs/*`) | Eval (`/evals/*`, `/v1/eval/*`) |
|---|---|---|
| `ENABLE_AUTH=false` | Full access | Full access |
| No groups in PROMPT.md | Allowed | 403 (everyone is `users`) |
| Groups + role `owners`/`admins`/`builders` | Allowed | Allowed |
| Groups + role `users` | Allowed | 403 |
| Groups + no match + `accessibility: private` | 403 (denied) | 403 (denied) |
| Groups + no match + `accessibility: public` | Allowed (as `users`) | 403 |
| Groups defined + `LDAP_URL` missing | Depends on accessibility | 403 |

### How it works

1. User authenticates via SSO/OIDC — the JWT `preferred_username` claim identifies the user.
2. The agent reads group-to-role mappings from PROMPT.md front matter (cached with mtime-based invalidation).
3. For each configured group, the agent queries LDAP to check if the user is a member (`member`, `uniqueMember`, or `memberUid` attributes).
4. The highest-priority matching role is assigned. If no groups match, the role is `denied` (private) or `users` (public).
5. LDAP results are cached in Redis (with in-memory fallback) for `LDAP_CACHE_TTL_SECONDS` (default: 300s).

### Two enforcement layers

- **LangGraph auth** (`deep_agent/aegra/auth.py`): gates chat endpoints (`/threads/*`, `/runs/*`). Raises `PermissionError` for `denied` role — blocks the conversation entirely.
- **FastAPI dependencies** (`deep_agent/aegra/eval_routes.py`): gates eval and dataset endpoints. Requires `owners`, `admins`, or `builders` role — returns HTTP 403 for `users` or `denied`.

### Setup

1. Define groups in `config/agent/PROMPT.md` front matter (see example above).
2. Set LDAP environment variables in `.env`:

```bash
LDAP_URL=ldaps://ldap.example.com
LDAP_BASE_UID=svcacct
LDAP_PASSWORD=your-password
# Optional:
# LDAP_GROUP_SEARCH_BASE=ou=adhoc,ou=managedGroups,dc=example,dc=com
# LDAP_TLS_VERIFY=true
# LDAP_CACHE_TTL_SECONDS=300
```

3. Set `ENABLE_AUTH=true` and configure SSO variables.

When `ENABLE_AUTH=false` (dev mode), LDAP is skipped entirely and all endpoints are accessible.

## MCP Server Configuration

MCP servers are defined in [`config/agent/mcp.json`](./config/agent/mcp.json) and attached to agents via the `mcps` frontmatter field in [`config/agent/PROMPT.md`](./config/agent/PROMPT.md) (orchestrator) or [`config/agent/subagents/*.md`](./config/agent/subagents/).

### Auth modes

| `auth_mode` | When to use | How credentials work |
|---|---|---|
| `sso` (default) | MCP accepts the same SSO token as the agent | User Bearer token forwarded on every tool call |
| `oauth` | MCP has a pre-registered OAuth client | User connects via chat UI; tokens stored encrypted in Redis |
| `dcr` | MCP supports OAuth Dynamic Client Registration | Agent registers at connect; per-user OAuth flow follows |

Set `"auth": false` for public/local MCP servers with no Authorization header.

### MCP Apps (interactive UI)

The agent advertises the MCP Apps UI extension on `initialize` and exposes host proxy routes used by Template UI:

| Endpoint | Method | Description |
|---|---|---|
| `/mcp/{name}/resources/read` | POST | Read a `ui://` Apps resource (HTML) |
| `/mcp/{name}/tools/call` | POST | App-initiated tool call (`visibility` must include `app`) |

Add any SEP-1865-compliant App server to `mcp.json` the same way as a normal MCP — no agent code changes.

Compliance smoke tests:

```bash
.venv/bin/python -m pytest tests/unit/aegra/test_mcp_apps_smoke.py -q
```

### Data lineage in chat

Connect the approved [Atlan MCP server](https://docs.atlan.com/product/capabilities/atlan-ai/how-tos/remote-mcp-overview) with per-user OAuth or DCR. Declare its registry key in the orchestrator's `mcps`. If you limit tools, allow the exact discovered traversal tool on the agent that runs it, including any configured prefix. A configured in-process subagent can inherit the server list or use a narrower list. Enable `features.mcp_apps_enabled` in the paired Template UI.

- A successful `traverse_lineage_tool` or `traverse_lineage` call with a declared `ui://` resource preserves the MCP App result, including its `_meta`. Without a resource, `artifact.lineage` preserves Atlan's `base_entity_guid`, `guid_entity_map` and `relations`, or a structured graph with roots, nodes and edges. Plain text remains text.
- Configured default and compiled subagents return their approved traversal views in `artifact.mcp_apps` on the parent task. The built-in `general-purpose` helper also supports this when enabled and authorized through the parent. Each view retains the child tool call ID, original server tool name, arguments and result. The child transcript stays in the child graph. Remote background agents use a separate protocol.
- DeepAgents validates middleware exclusions differently for a custom helper. If the active model profile excludes middleware beyond `PatchToolCallsMiddleware` or `SummarizationMiddleware`, the template leaves the built-in helper unchanged. Use direct traversal or a configured subagent for a lineage view in that case.
- The host includes an opaque `lineageScope` when additional traversals are permitted. Send it alongside `name` and `arguments` in the existing `POST /mcp/{name}/tools/call` body. Keep this field out of logs, widget input and MCP arguments. The agent checks current permissions for the originating agent and server, the authenticated user, deployment, and live app visibility.
- Every pod must share the existing `MCP_TOKEN_ENCRYPTION_KEY` for these follow-ups. If the key is absent, approval is required, or authorization has changed, use a new chat turn for further traversal. The same applies with OPA or active Guardian checks, which require the chat execution path. The proxy returns HTTP 403 for a missing or invalid scope. Existing results remain viewable. Earlier chats without a scope need a fresh traversal to enable follow-ups.

Run `.venv/bin/python -m pytest tests/unit/aegra/test_lineage.py -q` for scripted model, MCP adapter, checkpoint and proxy tests without live credentials.

### MCP URL by run mode

| Mode | `url` in `mcp.json` |
|---|---|
| `make local` (agent on host) | `http://localhost:5001/mcp` (default) |
| `make container` (MCP on host) | `http://host.containers.internal:5001/mcp` |

Alternate URLs are provided as `//` comments in `mcp.json` — uncomment the line you need.

### Wiring MCPs to agents

```yaml
---
name: analyst
model: gemini-2.5-pro
mcps:
  - template-mcp-server
tools:
  - calculate_bmi
  - search_web
---
```

- **Orchestrator:** add `mcps:` to `config/agent/PROMPT.md` frontmatter.
- **Subagent:** add `mcps:` to `config/agent/subagents/<name>.md` frontmatter.
- **Inheritance:** subagents without `mcps` inherit the orchestrator's list.
- **Validation:** every name in `mcps` must exist in `mcp.json` with `enabled: true`.
- **Resources:** optional `resources:` list of URI / `uriTemplate` strings (not resource names). Omit the key (or pass `[]`) to allow all URIs on the agent's MCP servers; list specific URIs to allowlist. Subagents without `resources:` inherit the orchestrator's list. Server scope follows `mcps:` if set, otherwise all enabled servers in `mcp.json`.

```yaml
resources:
  - template://about
  - template://echo/{text}
```

See `config/agent/mcp.json` for working SSO and DCR examples.

### Tool name prefix

When multiple MCP servers are configured, tool names are prefixed with the
server key (e.g. `search_mcp_prod_search_web`). Add `tool_prefix` to use a
shorter prefix:

```json
{
    "mcpServers": {
        "search-mcp-prod": {
            "url": "http://search:9090/mcp",
            "transport": "streamable_http",
            "enabled": true,
            "auth": true,
            "tool_prefix": "search"
        }
    }
}
```

## Project Structure

```
template-agent/
├── aegra.json                  # Aegra / LangGraph framework entry point
├── config/agent/
│   ├── PROMPT.md               # Orchestrator prompt + frontmatter
│   ├── subagents/              # Subagent definitions
│   ├── skills/                 # Skill documents and evals
│   ├── mcp.json                # MCP server registry
│   ├── runtime/agent.yaml      # Runtime config (cache, memory, providers)
│   └── deployment/values.yaml  # OpenShift/ArgoCD deployment reference values
├── deep_agent/
│   ├── aegra/                  # Graph, HTTP app, MCP OAuth, entrypoint
│   └── src/                    # Config loader, cache, memory, token budget, etc.
├── tests/
│   ├── unit/                   # Unit tests
│   ├── integration/            # Aegra integration and e2e tests
│   └── skills/                 # LLM-as-judge skill evaluations
├── compose.yaml                # Postgres + Redis (+ agent with --profile container)
├── Containerfile
└── deployment/                 # OpenShift and Kind overlays
```

## Testing

```bash
make test           # unit tests
make test-all       # unit + skills evals
make test-skills    # skills evaluations only
make test-cov       # unit tests with coverage
```

Skills evals auto-discover from `config/agent/skills/*/evals/evals.json`. See [`config/agent/evals/README.md`](./config/agent/evals/README.md) for Promptfoo and Lightspeed eval options.

```bash
# Code quality
ruff check . && ruff format .
pre-commit run --all-files
```

## Custom CA Certificates

If your environment uses a corporate or internal certificate authority, the container can trust it at startup without rebuilding the image.

**Compose** — set `CUSTOM_CA_FILE` in `.env` to the host path of your PEM bundle:

```bash
# .env
CUSTOM_CA_FILE=./certs/ca.pem
```

**Kubernetes** — create a Secret and mount it, then set `CUSTOM_CA_PATH`:

```yaml
env:
  - name: CUSTOM_CA_PATH
    value: /etc/custom-ca/ca.pem
volumeMounts:
  - name: custom-ca
    mountPath: /etc/custom-ca
    readOnly: true
volumes:
  - name: custom-ca
    secret:
      secretName: custom-ca
```

**Fallback URL** — for non-orchestrated environments (e.g. `podman run`), set `CUSTOM_CA_URL` to download the PEM at startup:

```bash
podman run -e CUSTOM_CA_URL=https://certs.example.com/ca.pem ...
```

If neither variable is set, or the download fails, the container starts normally with default system certs.

## Deployment

```bash
make container               # add TEMPORAL=on for a local Temporal server + UI
```

For production: configure TLS (`SSL_KEYFILE`, `SSL_CERTFILE`), use managed PostgreSQL and Redis, set `AGENT_PUBLIC_BASE_URL` to your HTTPS URL, and enable Langfuse tracing.

OpenShift manifests are in `deployment/overlays/openshift/`. Local full-stack Kubernetes testing: `make kind`.

## Links

- [Issues](https://github.com/redhat-data-and-ai/template-agent/issues)
- [template-mcp-server](https://github.com/redhat-data-and-ai/template-mcp-server)
- [template-ui](https://github.com/redhat-data-and-ai/template-ui)
- [LangGraph docs](https://langchain-ai.github.io/langgraph/)

## License

[Apache 2.0](LICENSE)
