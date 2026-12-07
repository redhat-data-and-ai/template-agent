"""LDAP connection settings loaded from environment variables.

Required when PROMPT.md has groups defined:
    LDAP_URL:               LDAP server URL (e.g. ldaps://ldap.example.com).
                            Base DN is derived from hostname automatically.
    LDAP_BASE_UID:          Service account uid for bind (e.g. svcacct).
    LDAP_PASSWORD:          Service account password.

Optional (have sensible defaults):
    LDAP_BIND_DN:           Full bind DN override (e.g. uid=svcacct,cn=users,cn=accounts,dc=ipa,dc=redhat,dc=com).
                            If set, takes precedence over the DN derived from LDAP_BASE_UID.
    LDAP_GROUP_SEARCH_BASE: Override group search subtree.
                            Default: ou=adhoc,ou=managedGroups,<derived base DN>.
    LDAP_USER_SEARCH_BASE:  Override user search subtree (service account checks).
                            Default: cn=users,cn=accounts,<derived base DN>.
    LDAP_SA_OBJECT_CLASS:   objectClass that marks a service account
                            (e.g. exampleServiceAccount). Empty = not used.
    LDAP_SA_ATTRIBUTE:      Attribute that marks a service account
                            (e.g. employeeType). Empty = not used.
    LDAP_SA_ATTRIBUTE_VALUE: Value of LDAP_SA_ATTRIBUTE for a service account
                            (e.g. service).
    LDAP_CACHE_TTL_SECONDS: Redis cache TTL for membership lookups (default: 300).
"""

from urllib.parse import urlparse

from pydantic import Field
from pydantic_settings import BaseSettings


class LdapSettings(BaseSettings):
    """LDAP connection configuration loaded from environment."""

    LDAP_URL: str = Field(default="")
    LDAP_BASE_UID: str = Field(default="", repr=False)
    LDAP_BIND_DN: str = Field(default="", repr=False)
    LDAP_PASSWORD: str = Field(default="", repr=False)
    LDAP_GROUP_SEARCH_BASE: str = Field(default="")
    LDAP_USER_SEARCH_BASE: str = Field(default="")
    LDAP_SA_OBJECT_CLASS: str = Field(default="")
    LDAP_SA_ATTRIBUTE: str = Field(default="")
    LDAP_SA_ATTRIBUTE_VALUE: str = Field(default="")
    LDAP_TLS_VERIFY: bool = Field(default=True)
    LDAP_CA_CERT_PATH: str = Field(
        default="", description="Path to CA cert PEM for LDAP TLS verification"
    )
    LDAP_CACHE_TTL_SECONDS: int = Field(default=300, ge=10, le=86400)

    def derive_base_dn(self) -> str:
        """Derive LDAP base DN from the URL hostname (e.g. ldap.example.com -> dc=example,dc=com)."""
        if not self.LDAP_URL:
            return ""
        try:
            hostname = urlparse(self.LDAP_URL).hostname or ""
            parts = hostname.split(".")
            if len(parts) < 2:
                return ""
            return ",".join(f"dc={p}" for p in parts[-2:])
        except Exception:
            return ""

    def get_bind_dn(self) -> str:
        """Construct the bind DN from LDAP_BIND_DN override or LDAP_BASE_UID."""
        if self.LDAP_BIND_DN:
            return self.LDAP_BIND_DN
        if not self.LDAP_BASE_UID:
            return ""
        base_dn = self.derive_base_dn()
        return f"uid={self.LDAP_BASE_UID},ou=users,{base_dn}"

    def get_group_search_base(self) -> str:
        """Return the group search base, defaulting to ou=adhoc,ou=managedGroups,<baseDn>."""
        if self.LDAP_GROUP_SEARCH_BASE:
            return self.LDAP_GROUP_SEARCH_BASE
        base_dn = self.derive_base_dn()
        if not base_dn:
            return ""
        return f"ou=adhoc,ou=managedGroups,{base_dn}"

    def get_user_search_base(self) -> str:
        """Return the user search base, defaulting to cn=users,cn=accounts,<baseDn>."""
        if self.LDAP_USER_SEARCH_BASE:
            return self.LDAP_USER_SEARCH_BASE
        base_dn = self.derive_base_dn()
        if not base_dn:
            return ""
        return f"cn=users,cn=accounts,{base_dn}"


ldap_settings = LdapSettings()
