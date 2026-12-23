"""MCP auth-flow integration tests (RHITAIF-1478).

**Do not run this package in parallel.** `pytest -n auto` is unsafe here, and
`pytest-xdist` is declared in `pyproject.toml` while not being installed, so
the hazard is latent rather than live. Two problems are structurally certain
with more than one worker against one Redis and one Postgres:

* The circuit breaker key is a single global, `aegra:circuit:mcp-servers`
  (`error_handling.py:126,163`). The autouse cleanup deletes `aegra:circuit:*`
  wholesale, so one worker wipes another's breaker mid-test, and the six
  deliberate timeouts in `test_timeout_and_retry.py` push the shared counter
  past the threshold of 5, after which every server returns no tools for
  everyone (`mcp.py:688-691`).
* `CREATE TABLE IF NOT EXISTS` (`mcp_token_store.py:188`) is not race-free in
  Postgres; two workers hitting it on a fresh database can collide on
  `pg_type_typname_nsp_index`.

Two other parallel hazards were considered and rejected as not worth guarding:
splitting the `TestGlobalStateIsolation` pair across workers makes it vacuous
rather than failing, and the `_free_port` bind-close-rebind race fails loudly
rather than silently.

The constraint is documented rather than engineered around, because hardening
against a runner that is not installed cannot be validated.
"""
