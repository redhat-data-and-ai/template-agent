# Service account credential key management

Scheduled workflows run as a service account (SA). Its credentials are sent and
stored encrypted with a Fernet key, `SA_CREDENTIAL_ENCRYPTION_KEY`. Whoever
deploys the agent (CI/CD, Helm values, a deployment service) provides this key
to two places:

- the **agent pod**, which decrypts credentials in memory just before an SSO login
- the **client that submits SA credentials** (for example a UI backend), which
  encrypts them before sending

The key must stay the same across redeploys. Changing it without the rotation
steps below makes stored credentials unreadable.

## Single agent

Generate one key, store it in your secrets manager, and inject it as
`SA_CREDENTIAL_ENCRYPTION_KEY`:

```bash
python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"
```

Use a key separate from `MCP_TOKEN_ENCRYPTION_KEY`: the client that encrypts SA
credentials needs this key, and should not be able to read MCP tokens.

## Many agents (optional)

To avoid storing one key per agent, keep a single master key and derive each
agent's key at deploy time. Each agent still gets its own key, so a leak exposes
only that agent's credentials.

Secrets manager, one entry for all agents:

```
sa-credential-master
  current:  "<master key>"
  previous: ""            # empty except during a rotation
```

At each deploy:

```python
import base64
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.hkdf import HKDF


def derive_sa_key(master_key: str, agent: str, org: str = "") -> str:
    namespace = f"{org}/{agent}" if org else agent
    raw = HKDF(
        algorithm=hashes.SHA256(),
        length=32,
        salt=None,
        info=f"sa-credentials:{namespace}".encode(),
    ).derive(master_key.encode())
    return base64.urlsafe_b64encode(raw).decode()


env["SA_CREDENTIAL_ENCRYPTION_KEY"] = derive_sa_key(secrets.current, agent, org)
if secrets.previous:
    env["SA_CREDENTIAL_ENCRYPTION_KEY_PREVIOUS"] = derive_sa_key(
        secrets.previous, agent, org
    )
```

- `agent` / `org` must match the pod's `DEPLOYED_AGENT_NAME` / `DEPLOYED_AGENT_ORG`
  (no org → agent name only).
- Only derived keys reach pods and clients; the master key never leaves the
  deployment tooling.
- Don't change the `info` string: it would change every agent's key.

## Rotation

| Step | Current key | Previous key | Action |
|---|---|---|---|
| Normal | `K1` | not set | Pod and client get `K1` |
| Rotate | `K2` | `K1` | Restart the agent. On startup it re-encrypts stored credentials to `K2` and logs `sa_ciphertext_rotated count=N` |
| Finish | `K2` | not set | Remove the previous key once every agent has logged `sa_ciphertext_rotated` |

With derived keys, rotate the master (`current` → `previous`, new `current`) and
restart every agent; each derives its own `K1` / `K2`.

Rules:

1. **Don't remove the previous key early.** An agent not yet restarted still has
   credentials encrypted with it.
2. **Don't start a new rotation while a previous key is set.** Finish one first.

## What the agent does

- Decrypts with the current key, then the previous key (`identity/cipher.py`).
- On startup, if a previous key is set, re-encrypts this agent's stored
  credentials to the current key (`broker.reencrypt_all`). Other agents' data is
  never touched, and startup is never blocked.
- Nothing records which key encrypted a file; the decrypt attempt tells.
