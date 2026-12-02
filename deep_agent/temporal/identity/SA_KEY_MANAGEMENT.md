# Service account credential key management

Service account (SA) passwords are stored encrypted (Fernet). Each agent has its
own key, derived by Agent Engine from one platform master key.

## Vault

One entry for the whole platform:

```
<env-vault>/platform/sa-credential-master
  current:  "<master key>"
  previous: ""            # empty except during a rotation
```

Generate a master key:

```bash
python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"
```

## On every agent deploy (Agent Engine)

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


env["SA_CREDENTIAL_ENCRYPTION_KEY"] = derive_sa_key(vault.current, agent, org)
if vault.previous:
    env["SA_CREDENTIAL_ENCRYPTION_KEY_PREVIOUS"] = derive_sa_key(
        vault.previous, agent, org
    )
```

Inject the same values into the **agent pod** and that agent's **template-ui BFF**.

- `agent` / `org` must match `DEPLOYED_AGENT_NAME` / `DEPLOYED_AGENT_ORG`. No org → agent name only.
- Never send the master key to a pod or BFF. Only derived keys leave Agent Engine.
- Do not change the `info` string: it would change every agent's key.

## Rotation

| Step | `current` | `previous` | Action |
|---|---|---|---|
| Normal | `M1` | empty | Agents get `key(M1)` |
| Rotate | `M2` | `M1` | Restart **all** agents. Each re-encrypts its files to `key(M2)` at startup and logs `sa_ciphertext_rotated count=N` |
| Finish | `M2` | empty | Clear `previous` only after every agent has logged `sa_ciphertext_rotated` |

Rules:

1. **Never clear `previous` early.** An agent not yet restarted still has files on the old key.
2. **Never rotate while `previous` is set.** Finish one rotation before starting the next.

## Agent side (already implemented)

- Decrypts with the current key, then the previous key (`cipher.py`).
- On startup, if the previous key is set, re-encrypts all of this agent's files (`broker.reencrypt_all`, called from `http_app.py`).
- Nothing records which key a file used; the decrypt attempt tells.
