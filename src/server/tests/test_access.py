"""Who may reach which plane: the admin password, the composer password, the API key and the exposure they gate."""

import pytest
from fastapi.testclient import TestClient

from qmc import access, credential, settings
from qmc.app import create_app
from qmc.settings import ServerSettings, Settings
from qmc.store import Store

BASE = "http://127.0.0.1:8870"
LAN = "http://192.168.1.19:8870"
TOKEN = "tok-123"
KEY = "a-long-api-key-0123456789"


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("QMC_HOME", str(tmp_path / "home"))
    settings.activate(Settings())
    return tmp_path


def make(home, *, base=BASE, **server) -> TestClient:
    config = Settings(server=ServerSettings(**server))
    return TestClient(create_app(config, store=Store(home / "tracks"), local_token=TOKEN), base_url=base)


def passwords(admin=False, composer=False):
    if admin:
        credential.ADMIN.set_password("admin-password")
    if composer:
        credential.COMPOSER.set_password("composer-password")


# ── Exposure ───────────────────────────────────────────────────────────────


def test_a_default_install_listens_on_this_machine_and_asks_for_nothing(home):
    client = make(home)
    assert access.effective_host(Settings()) == "127.0.0.1"
    assert client.get("/api/engines").status_code == 200
    assert client.get("/admin/overview").status_code == 200


def test_the_network_is_refused_until_both_passwords_exist(home):
    config = Settings(server=ServerSettings(host="0.0.0.0"))
    assert {i.code for i in access.issues(config)} == {"unauthenticated_admin", "unauthenticated_composer"}
    assert access.effective_host(config) == "127.0.0.1"
    passwords(admin=True)
    assert access.effective_host(config) == "127.0.0.1"  # one is not enough
    passwords(composer=True)
    assert access.issues(config) == []
    assert access.effective_host(config) == "0.0.0.0"


def test_a_scope_with_no_password_behind_it_is_reported_and_leaves_loopback_open(home):
    config = Settings(server=ServerSettings(composer_auth_scope="always", admin_auth_scope="always"))
    assert {i.code for i in access.issues(config)} == {
        "admin_password_required_by_scope", "composer_password_required_by_scope",
    }
    client = make(home, composer_auth_scope="always", admin_auth_scope="always")
    assert client.get("/api/engines").status_code == 200
    assert client.get("/admin/overview").status_code == 200  # first run: the dashboard must be able to set one


def test_saving_a_configuration_that_cannot_be_exposed_is_refused(home):
    client = make(home)
    reply = client.put("/admin/config", json={"server": {"host": "0.0.0.0"}})
    assert reply.status_code == 400 and reply.json()["error"]["code"] == "unauthenticated_admin"
    passwords(admin=True, composer=True)
    client.post("/admin/session", json={"password": "admin-password"})
    assert client.put("/admin/config", json={"server": {"host": "0.0.0.0"}}).status_code == 200


# ── The composer's gate ────────────────────────────────────────────────────


def test_on_the_network_the_composer_asks_and_a_password_opens_it(home):
    passwords(admin=True, composer=True)
    client = make(home, base=LAN, host="0.0.0.0", api_key=KEY)
    refused = client.get("/api/engines")
    assert refused.status_code == 401 and refused.json()["error"]["code"] == "composer_login_required"
    assert client.get("/api/composer/session").json() == {"required": True, "authenticated": False}

    assert client.post("/api/composer/session", json={"password": "wrong"}).status_code == 401
    assert client.post("/api/composer/session", json={"password": "composer-password"}).status_code == 204
    assert client.get("/api/engines").status_code == 200
    assert client.get("/api/composer/session").json() == {"required": True, "authenticated": True}

    client.delete("/api/composer/session")
    assert client.get("/api/engines").status_code == 401


def test_the_composer_password_does_not_open_the_control_plane(home):
    passwords(admin=True, composer=True)
    client = make(home, base=LAN, host="0.0.0.0")
    client.post("/api/composer/session", json={"password": "composer-password"})
    assert client.get("/api/engines").status_code == 200
    denied = client.get("/admin/overview")
    assert denied.status_code == 401 and denied.json()["error"]["code"] == "admin_login_required"


def test_the_api_key_opens_the_composer_and_not_the_control_plane(home):
    passwords(admin=True, composer=True)
    client = make(home, base=LAN, host="0.0.0.0", api_key=KEY)
    assert client.get("/api/engines", headers={"Authorization": f"Bearer {KEY}"}).status_code == 200
    wrong = client.get("/api/engines", headers={"Authorization": "Bearer nope"})
    assert wrong.status_code == 401 and wrong.json()["error"]["code"] == "invalid_api_key"
    assert client.get("/admin/overview", headers={"Authorization": f"Bearer {KEY}"}).status_code == 401


def test_an_admin_session_and_the_local_token_open_the_composer(home):
    passwords(admin=True, composer=True)
    client = make(home, base=LAN, host="0.0.0.0")
    assert client.get("/api/engines", headers={"X-QMC-Admin-Token": TOKEN}).status_code == 200
    assert client.get("/api/engines", headers={"X-QMC-Admin-Token": "nope"}).status_code == 401
    client.post("/admin/session", json={"password": "admin-password"})
    assert client.get("/api/engines").status_code == 200


def test_on_this_machine_the_scope_decides_whether_the_composer_asks(home):
    passwords(composer=True)
    open_here = make(home)  # network scope: whoever sits at the machine is not asked
    assert open_here.get("/api/engines").status_code == 200
    assert open_here.get("/api/composer/session").json() == {"required": False, "authenticated": True}

    always = make(home, composer_auth_scope="always")
    assert always.get("/api/engines").status_code == 401
    assert always.post("/api/composer/session", json={"password": "composer-password"}).status_code == 204
    assert always.get("/api/engines").status_code == 200


def test_the_login_is_throttled(home):
    passwords(composer=True)
    client = make(home, composer_auth_scope="always")
    for _ in range(5):
        client.post("/api/composer/session", json={"password": "wrong"})
    locked = client.post("/api/composer/session", json={"password": "composer-password"})
    assert locked.status_code == 429


# ── Managing the passwords ─────────────────────────────────────────────────


def test_the_admin_sets_and_removes_the_composer_password(home):
    client = make(home)
    assert client.get("/admin/overview").json()["composerPasswordSet"] is False
    assert client.post("/admin/composer/password", json={"new": "short"}).status_code == 400
    assert client.post("/admin/composer/password", json={"new": "composer-password"}).status_code == 200
    assert client.get("/admin/overview").json()["composerPasswordSet"] is True
    assert client.delete("/admin/composer/password").status_code == 200
    assert not credential.COMPOSER.is_set()


def test_changing_the_composer_password_ends_its_sessions(home):
    passwords(composer=True)
    client = make(home, composer_auth_scope="always")
    client.post("/api/composer/session", json={"password": "composer-password"})
    assert client.get("/api/engines").status_code == 200
    client.post("/admin/composer/password", json={"new": "another-password"})
    assert client.get("/api/engines").status_code == 401


def test_a_password_a_gate_depends_on_cannot_be_removed(home):
    passwords(admin=True, composer=True)
    exposed = make(home, base=LAN, host="0.0.0.0")
    exposed.post("/admin/session", json={"password": "admin-password"})
    assert exposed.delete("/admin/composer/password").status_code == 409
    assert exposed.delete("/admin/password").status_code == 409
    assert credential.COMPOSER.is_set() and credential.ADMIN.is_set()


def test_the_overview_says_where_it_listens_and_what_is_wrong(home):
    client = make(home, host="0.0.0.0")
    body = client.get("/admin/overview").json()
    assert body["server"]["host"] == "0.0.0.0" and body["effectiveHost"] == "127.0.0.1" and body["exposed"] is False
    assert {i["code"] for i in body["issues"]} == {"unauthenticated_admin", "unauthenticated_composer"}


# ── Names ──────────────────────────────────────────────────────────────────


def test_a_name_the_server_is_not_reachable_at_is_refused_unless_it_is_allowed(home):
    passwords(admin=True, composer=True)
    client = make(home, base="http://studio.example:8870", host="0.0.0.0")
    assert client.get("/health").status_code == 421
    allowed = make(home, base="http://studio.example:8870", host="0.0.0.0", allowed_hosts=["studio.example"])
    assert allowed.get("/health").status_code == 200
