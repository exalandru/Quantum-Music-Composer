"""Who may reach which plane, in one place.

Two planes, two audiences. `/admin` is the control plane: it edits the configuration, starts downloads and restarts the
process, and its audience is the person who runs this server. `/api` is the composer: it is driven by that person's
browser, by any other person they let in, and by other applications.

* **Admin password**: asked for whenever one is set. `admin_auth_scope: always` makes one mandatory.
* **Composer password**: asked for when the server is reachable beyond this machine (`composer_auth_scope: network`)
  or on every machine (`always`). Whoever sits at the server is not asked under `network`.
* **API key**: a machine credential for other applications (`Authorization: Bearer`). It opens `/api` and not `/admin`.
* **The local token** (menubar app, CLI) and an **admin session** open everything: the admin is the stronger credential.

**Exposure is conditional.** `server.host` beyond loopback is honoured only when both passwords exist
(`issues`). Otherwise the server listens on loopback and the dashboard says why: a configuration that cannot start
would take away the very screen that repairs it.
"""

from __future__ import annotations

import ipaddress
import secrets
import socket
from dataclasses import dataclass

from qmc import credential, hosts
from qmc.session import SessionStore
from qmc.settings import LOOPBACK_HOSTS, AuthScope, Settings


@dataclass(frozen=True)
class Issue:
    code: str
    #: The setting to repair, for the screen that offers the repair.
    field: str
    message: str
    #: Whether this stops the server listening beyond loopback. Scope issues do not: they only leave a gate open on
    #: a machine that is already loopback-only.
    blocks_exposure: bool


def issues(settings: Settings) -> list[Issue]:
    """What is wrong with this configuration, as data. Nothing is repaired here, silently or otherwise."""
    server = settings.server
    exposed = server.host not in LOOPBACK_HOSTS
    admin_set = credential.ADMIN.is_set()
    composer_set = credential.COMPOSER.is_set()
    found: list[Issue] = []
    if exposed and not admin_set:
        found.append(Issue(
            "unauthenticated_admin", "admin password",
            f"host={server.host!r} makes this server reachable beyond this machine: an admin password is mandatory "
            "before the control plane can be reachable from the network. Set one in the dashboard.", True,
        ))
    if exposed and not composer_set:
        found.append(Issue(
            "unauthenticated_composer", "composer password",
            f"host={server.host!r} makes this server reachable beyond this machine: a composer password is mandatory "
            "before anyone on the network can compose. Set one in the dashboard.", True,
        ))
    if server.admin_auth_scope == "always" and not admin_set:
        found.append(Issue(
            "admin_password_required_by_scope", "admin password",
            "The admin password is asked for even on this machine, and none is set. Set one in the dashboard, or put "
            "that setting back to the network only.", False,
        ))
    if server.composer_auth_scope == "always" and not composer_set:
        found.append(Issue(
            "composer_password_required_by_scope", "composer password",
            "The composer password is asked for even on this machine, and none is set. Set one in the dashboard, or "
            "put that setting back to the network only.", False,
        ))
    return found


def effective_host(settings: Settings) -> str:
    """Where the server really listens: the configured host, unless the credentials it needs are missing."""
    if settings.server.host in LOOPBACK_HOSTS:
        return settings.server.host
    return "127.0.0.1" if any(i.blocks_exposure for i in issues(settings)) else settings.server.host


def lan_addresses() -> list[str]:
    """This machine's IPv4 addresses on a network, for the dashboard to show once the server is reachable on one."""
    found: set[str] = set()
    for name in hosts.local_host_names():
        try:
            address = ipaddress.ip_address(name)
        except ValueError:
            continue
        if address.version == 4 and not address.is_loopback and not address.is_link_local:
            found.add(str(address))
    # The address a packet to the outside would leave from; no packet is sent by connecting a datagram socket.
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
            probe.connect(("192.0.2.1", 9))
            primary = probe.getsockname()[0]
        if primary and not primary.startswith("127."):
            found.add(primary)
    except OSError:
        pass
    return sorted(found)


def bearer_of(authorization: str | None) -> str:
    scheme, _, token = (authorization or "").partition(" ")
    return token.strip() if scheme.lower() == "bearer" else ""


def same_secret(presented: str, expected: str) -> bool:
    """On bytes: `compare_digest` rejects a non-ASCII `str`, and a key with an accent in it is a key somebody picks."""
    return secrets.compare_digest(presented.strip().encode("utf-8"), expected.strip().encode("utf-8"))


class Access:
    """The rules, over one running application's state (a test can hold two apps, so no module state)."""

    def __init__(
        self, settings: Settings, *, admin_sessions: SessionStore, composer_sessions: SessionStore,
        local_token: str | None,
    ) -> None:
        self.settings = settings
        self.admin_sessions = admin_sessions
        self.composer_sessions = composer_sessions
        self.local_token = local_token
        self.host = effective_host(settings)

    @property
    def exposed(self) -> bool:
        return self.host not in LOOPBACK_HOSTS

    def binds(self, scope: AuthScope) -> bool:
        """One truth table, asked of both planes: `always` binds everywhere, `network` once the socket is open."""
        return scope == "always" or self.exposed

    @property
    def admin_gate_binds(self) -> bool:
        return self.binds(self.settings.server.admin_auth_scope)

    @property
    def composer_gate_binds(self) -> bool:
        return self.binds(self.settings.server.composer_auth_scope)

    def composer_required(self) -> bool:
        """Whether a request with no credential is refused right now. A gate with no password behind it is open."""
        return self.composer_gate_binds and credential.COMPOSER.is_set()

    def is_local(self, token: str | None) -> bool:
        return bool(self.local_token and token and same_secret(token, self.local_token))

    def is_admin(self, cookie: str | None, token: str | None) -> bool:
        return self.admin_sessions.validate(cookie) or self.is_local(token)

    def api_key_matches(self, authorization: str | None) -> bool:
        expected = self.settings.server.api_key
        presented = bearer_of(authorization)
        return bool(expected and presented and same_secret(presented, expected))

    def admits_composer(
        self, *, authorization: str | None, admin_cookie: str | None, composer_cookie: str | None, token: str | None
    ) -> bool:
        if self.is_admin(admin_cookie, token):
            return True
        if self.composer_sessions.validate(composer_cookie):
            return True
        if self.api_key_matches(authorization):
            return True
        return not self.composer_required()
