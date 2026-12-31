"""Contract tests for EventStorage adapters, Azure blob layout, encryption at rest, and optional-extra isolation."""

from __future__ import annotations

import base64
import hashlib
import hmac
import importlib
import json
import sys
import types
from dataclasses import dataclass
from typing import Any

import pytest

from onmysayso_memory.memory import Event, LogMemory
from onmysayso_memory.people import NullPeopleMemory, PersonId, StoragePeopleMemory
from onmysayso_memory.storage import EncryptedStorage, LocalSQLiteStorage, MemoryStorage
from onmysayso_memory.storage_azure import AzureBlobStorage, validate_azure_location
from onmysayso_memory.storage_crypto import AesGcmCipher, load_key_from_env


# --------------------------------------------------------------------------------------------- test fakes

@dataclass(frozen=True)
class FakeBlobProps:
    name: str


class FakeBlobDownloader:
    def __init__(self, data: bytes) -> None:
        self._data = data

    def readall(self) -> bytes:
        return self._data


class FakeContainerClient:
    """In-memory fake Azure ContainerClient implementing only the methods AzureBlobStorage uses."""

    def __init__(self) -> None:
        self.blobs: dict[str, bytes] = {}
        self.uploads: list[tuple[str, bool]] = []

    def upload_blob(self, name: str, data: bytes, *, overwrite: bool = False) -> None:
        self.uploads.append((name, overwrite))
        if not overwrite and name in self.blobs:
            raise ValueError(f"blob already exists: {name}")
        self.blobs[name] = bytes(data)

    def list_blobs(self, *, name_starts_with: str | None = None) -> list[FakeBlobProps]:
        prefix = name_starts_with or ""
        return [FakeBlobProps(name=k) for k in sorted(self.blobs) if k.startswith(prefix)]

    def download_blob(self, name: str) -> FakeBlobDownloader:
        if name not in self.blobs:
            raise KeyError(f"blob not found: {name}")
        return FakeBlobDownloader(self.blobs[name])


class FakeCipher:
    """Deterministic authenticated fake cipher (HMAC-SHA256 tag + stream XOR) for offline tests."""

    def __init__(self, secret: bytes = b"test-only-fake-cipher-key-32byte") -> None:
        self._secret = secret

    def _mask(self, length: int, aad: bytes) -> bytes:
        out = bytearray()
        counter = 0
        while len(out) < length:
            out.extend(hashlib.sha256(self._secret + aad + counter.to_bytes(4, "big")).digest())
            counter += 1
        return bytes(out[:length])

    def encrypt(self, plaintext: bytes, aad: bytes = b"") -> bytes:
        mask = self._mask(len(plaintext), aad)
        body = bytes(a ^ b for a, b in zip(plaintext, mask, strict=True))
        tag = hmac.new(self._secret, aad + body, hashlib.sha256).digest()
        return tag + body

    def decrypt(self, ciphertext: bytes, aad: bytes = b"") -> bytes:
        if len(ciphertext) < 32:
            raise ValueError("ciphertext too short")
        tag, body = ciphertext[:32], ciphertext[32:]
        expected = hmac.new(self._secret, aad + body, hashlib.sha256).digest()
        if not hmac.compare_digest(tag, expected):
            raise ValueError("authentication tag mismatch")
        mask = self._mask(len(body), aad)
        return bytes(a ^ b for a, b in zip(body, mask, strict=True))


def ev(
    text: str,
    *,
    person: str = "alex",
    session: str = "s1",
    kind: str = "remember",
    ts: float = 1_700_000_000.0,
    **kw: Any,
) -> Event:
    return Event(session_id=session, said_by=person, kind=kind, text=text, ts=ts, **kw)


@pytest.fixture(params=["sqlite", "memory", "azure", "encrypted_memory", "encrypted_azure"])
def storage(request: pytest.FixtureRequest, tmp_path: Any) -> Any:
    kind = request.param
    if kind == "sqlite":
        return LocalSQLiteStorage(LogMemory(tmp_path / "local.sqlite"))
    if kind == "memory":
        return MemoryStorage()
    if kind == "azure":
        fake = FakeContainerClient()
        return AzureBlobStorage(
            "https://acme.blob.core.windows.net",
            "onmysayso-memory",
            "zones/work",
            local_cache=tmp_path / "azure_cache.sqlite",
            container_client_factory=lambda: fake,
        )
    if kind == "encrypted_memory":
        return EncryptedStorage(MemoryStorage(), FakeCipher(), zone="test")
    fake = FakeContainerClient()
    inner = AzureBlobStorage(
        "https://acme.blob.core.windows.net",
        "onmysayso-memory",
        "zones/work-enc",
        local_cache=tmp_path / "azure_enc_cache.sqlite",
        container_client_factory=lambda: fake,
    )
    return EncryptedStorage(inner, FakeCipher(), zone="work")


# --------------------------------------------------------------------------------------------- contract tests

def test_storage_append_and_scan_filters(storage: Any) -> None:
    storage.append(ev("likes espresso", person="alex", session="s1", kind="remember", ts=100.0))
    storage.append(ev("morning hello", person="alex", session="s1", kind="utterance", ts=200.0))
    storage.append(ev("walks the dog", person="sam", session="s2", kind="remember", ts=300.0))

    assert len(storage.scan(person="alex")) == 2
    assert [e.text for e in storage.scan(person="alex", kinds=("remember",))] == ["likes espresso"]
    assert [e.text for e in storage.scan(session_id="s2")] == ["walks the dog"]
    assert [e.text for e in storage.scan(since=150.0, until=250.0)] == ["morning hello"]
    assert len(storage.scan(limit=2)) == 2
    assert storage.health() == "ok"


def test_storage_search_matches_text_and_raw_transcript(storage: Any) -> None:
    storage.append(ev("Grandma birthday is March 3", person="alex", session="s1", ts=100.0))
    storage.append(
        ev("set timer for Siobhan", raw_transcript="set timer for shivon", person="alex", session="s2", ts=200.0)
    )
    storage.append(ev("Grandma likes tulips", person="sam", session="s3", ts=300.0))

    hits = storage.search("grandma birthday", person="alex")
    assert len(hits) == 1 and "March 3" in hits[0].text
    assert len(storage.search("shivon", person="alex")) == 1
    assert len(storage.search("grandma", session_id="s3")) == 1
    assert storage.search("", person="alex") == []


def test_storage_tombstone_by_id_hides_and_include_tombstoned_shows(storage: Any) -> None:
    id1 = storage.append(ev("spare key under pot", person="alex", session="s1", ts=100.0))
    storage.append(ev("wifi password on fridge", person="alex", session="s1", ts=200.0))

    assert storage.tombstone(event_ids=[id1]) == 1
    assert storage.tombstone(event_ids=[id1]) == 0
    assert [e.text for e in storage.scan(person="alex")] == ["wifi password on fridge"]
    assert storage.search("spare key", person="alex") == []
    assert len(storage.scan(person="alex", include_tombstoned=True)) == 2


def test_storage_tombstone_by_query_and_before_and_requires_selector(storage: Any) -> None:
    storage.append(ev("old note about alpha", person="alex", session="s1", ts=100.0))
    storage.append(ev("newer note about beta", person="alex", session="s2", ts=500.0))
    storage.append(ev("sam note about beta", person="sam", session="s3", ts=500.0))

    assert storage.tombstone(person="alex", before=200.0) == 1
    assert [e.text for e in storage.scan(person="alex")] == ["newer note about beta"]

    assert storage.tombstone(person="alex", query="beta") == 1
    assert storage.scan(person="alex") == []
    assert [e.text for e in storage.scan(person="sam")] == ["sam note about beta"]

    with pytest.raises(ValueError):
        storage.tombstone()


def test_storage_list_sessions_filters_and_excludes_fully_tombstoned(storage: Any) -> None:
    id1 = storage.append(ev("first", person="alex", session="sess-a", ts=100.0))
    storage.append(ev("second", person="alex", session="sess-b", ts=200.0))
    storage.append(ev("third", person="sam", session="sess-c", ts=300.0))

    assert storage.list_sessions(person="alex") == ["sess-b", "sess-a"]
    assert storage.list_sessions(person="alex", since=150.0) == ["sess-b"]
    assert storage.tombstone(event_ids=[id1]) == 1
    assert storage.list_sessions(person="alex") == ["sess-b"]


def test_storage_refuses_no_store_and_guest_events(storage: Any) -> None:
    with pytest.raises(ValueError):
        storage.append(ev("secret", no_store=True))
    with pytest.raises(ValueError):
        storage.append(ev("guest chat", guest=True))


# --------------------------------------------------------------------------------------------- Azure specifics

def test_azure_no_blob_overwritten_and_layout_and_tombstone_blob(tmp_path: Any) -> None:
    fake = FakeContainerClient()
    s1 = AzureBlobStorage(
        "https://acme.blob.core.windows.net",
        "onmysayso-memory",
        "zones/work",
        local_cache=tmp_path / "cache1.sqlite",
        container_client_factory=lambda: fake,
        writer_id="writer1",
    )
    eid = s1.append(ev("sprint planning is Tuesday", person="alex", session="s1", ts=1_700_000_000.0))

    assert all(overwrite is False for _, overwrite in fake.uploads)
    event_blobs = [k for k in fake.blobs if k.startswith("zones/work/events/alex/dt=")]
    assert len(event_blobs) == 1
    original_bytes = fake.blobs[event_blobs[0]]

    assert s1.tombstone(event_ids=[eid], person="alex", reason="forget") == 1
    assert fake.blobs[event_blobs[0]] == original_bytes  # original event blob untouched
    tomb_blobs = [k for k in fake.blobs if k.startswith("zones/work/tombstones/alex/dt=")]
    assert len(tomb_blobs) == 1
    assert all(overwrite is False for _, overwrite in fake.uploads)

    # A second cold reader syncing from the same container sees the tombstone and hides the event.
    s2 = AzureBlobStorage(
        "https://acme.blob.core.windows.net",
        "onmysayso-memory",
        "zones/work",
        local_cache=tmp_path / "cache2.sqlite",
        container_client_factory=lambda: fake,
        writer_id="writer2",
    )
    assert s2.scan(person="alex") == []
    assert s2.search("sprint", person="alex") == []
    assert len(s2.scan(person="alex", include_tombstoned=True)) == 1


def test_azure_prefix_boundaries_isolate_zones_in_same_container(tmp_path: Any) -> None:
    fake = FakeContainerClient()
    work = AzureBlobStorage(
        "https://acme.blob.core.windows.net",
        "onmysayso-memory",
        "zones/work",
        local_cache=tmp_path / "w.sqlite",
        container_client_factory=lambda: fake,
    )
    demo = AzureBlobStorage(
        "https://acme.blob.core.windows.net",
        "onmysayso-memory",
        "zones/demo",
        local_cache=tmp_path / "d.sqlite",
        container_client_factory=lambda: fake,
    )
    work.append(ev("work Q4 roadmap", person="alex", session="w1"))
    demo.append(ev("demo test item", person="alex", session="d1"))

    assert [e.text for e in work.scan()] == ["work Q4 roadmap"]
    assert [e.text for e in demo.scan()] == ["demo test item"]


def test_azure_refuses_person_private_no_store_and_guest_without_uploading(tmp_path: Any) -> None:
    fake = FakeContainerClient()
    s = AzureBlobStorage(
        "https://acme.blob.core.windows.net",
        "onmysayso-memory",
        "zones/work",
        local_cache=tmp_path / "cache.sqlite",
        container_client_factory=lambda: fake,
    )
    for bad in (
        ev("private diary", visibility="person"),
        ev("off the record", no_store=True),
        ev("guest remark", guest=True),
    ):
        with pytest.raises(ValueError):
            s.append(bad)
    assert fake.blobs == {}


@pytest.mark.parametrize("bad_cfg", [
    {
        "account_url": "https://a.blob.core.windows.net",
        "container": "c",
        "connection_string": "DefaultEndpointsProtocol=https",
    },
    {"account_url": "https://a.blob.core.windows.net", "container": "c", "account_key": "fake"},
    {"account_url": "https://a.blob.core.windows.net", "container": "c", "sas": "sv=2022"},
    {"account_url": "https://a.blob.core.windows.net?sig=abc123", "container": "c"},
    {"account_url": "https://a.blob.core.windows.net", "container": "c", "prefix": "p?sig=xyz"},
    {"account_url": "https://a.blob.core.windows.net", "container": "c", "prefix": "AccountKey=xyz"},
    {"account_url": "http://insecure.blob.core.windows.net", "container": "c"},
])
def test_azure_rejects_secrets_and_insecure_urls_in_config(bad_cfg: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        validate_azure_location(bad_cfg)


def test_azure_uses_default_azure_credential_only_when_no_factory_injected(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    created: dict[str, Any] = {}
    fake_client = FakeContainerClient()

    class StubCredential:
        def __init__(self) -> None:
            created["cred"] = self

    class StubContainerClient:
        def __init__(self, *, account_url: str, container_name: str, credential: Any) -> None:
            created["account_url"] = account_url
            created["container_name"] = container_name
            created["passed_cred"] = credential

        def upload_blob(self, name: str, data: bytes, *, overwrite: bool = False) -> None:
            fake_client.upload_blob(name, data, overwrite=overwrite)

        def list_blobs(self, *, name_starts_with: str | None = None) -> list[FakeBlobProps]:
            return fake_client.list_blobs(name_starts_with=name_starts_with)

        def download_blob(self, name: str) -> FakeBlobDownloader:
            return fake_client.download_blob(name)

    azure_mod = types.ModuleType("azure")
    id_mod = types.ModuleType("azure.identity")
    id_mod.DefaultAzureCredential = StubCredential  # type: ignore[attr-defined]
    storage_mod = types.ModuleType("azure.storage")
    blob_mod = types.ModuleType("azure.storage.blob")
    blob_mod.ContainerClient = StubContainerClient  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "azure", azure_mod)
    monkeypatch.setitem(sys.modules, "azure.identity", id_mod)
    monkeypatch.setitem(sys.modules, "azure.storage", storage_mod)
    monkeypatch.setitem(sys.modules, "azure.storage.blob", blob_mod)

    s = AzureBlobStorage(
        "https://acme.blob.core.windows.net",
        "onmysayso-memory",
        "zones/work",
        local_cache=tmp_path / "c.sqlite",
    )
    assert created == {}  # lazy until first call
    s.append(ev("hello from stub", person="alex"))
    assert created["passed_cred"] is created["cred"]
    assert created["account_url"] == "https://acme.blob.core.windows.net"
    assert created["container_name"] == "onmysayso-memory"


# --------------------------------------------------------------------------------------------- Encryption specifics

def test_encrypted_storage_hides_plaintext_in_inner_and_aad_tamper_fails() -> None:
    inner = MemoryStorage()
    enc = EncryptedStorage(inner, FakeCipher(), zone="work")
    enc.append(ev("confidential project zebra", raw_transcript="project zebra", person="alex", meta={"tag": "secret"}))

    raw_events = inner.scan()
    assert len(raw_events) == 1
    assert "zebra" not in raw_events[0].text
    assert "zebra" not in raw_events[0].raw_transcript
    assert "secret" not in json.dumps(raw_events[0].meta)

    got = enc.scan()
    assert len(got) == 1
    assert got[0].text == "confidential project zebra"
    assert got[0].raw_transcript == "project zebra"
    assert got[0].meta == {"tag": "secret"}

    # Tampering with AAD (wrong zone or wrong speaker on inner event) must fail decryption.
    wrong_zone = EncryptedStorage(inner, FakeCipher(), zone="home")
    with pytest.raises(ValueError):
        wrong_zone.scan()


def test_load_key_from_env_and_cipher_repr() -> None:
    good_key = base64.b64encode(b"0123456789abcdef0123456789abcdef").decode("ascii")
    assert len(load_key_from_env("ONMYSAYSO_WORK_KEY", {"ONMYSAYSO_WORK_KEY": good_key})) == 32
    assert "012345" not in repr(AesGcmCipher(b"0123456789abcdef0123456789abcdef"))

    with pytest.raises(ValueError):
        load_key_from_env("ONMYSAYSO_WORK_KEY", {})
    with pytest.raises(ValueError):
        load_key_from_env("ONMYSAYSO_WORK_KEY", {"ONMYSAYSO_WORK_KEY": "not-valid-base64!!!"})
    with pytest.raises(ValueError):
        load_key_from_env("ONMYSAYSO_WORK_KEY", {"ONMYSAYSO_WORK_KEY": base64.b64encode(b"short").decode("ascii")})
    with pytest.raises(ValueError):
        load_key_from_env("bad env name", {"bad env name": good_key})


# --------------------------------------------------------------------------------------------- PeopleMemory wrappers

def test_storage_people_memory_and_null_people_memory(tmp_path: Any) -> None:
    alex, sam = PersonId("alex"), PersonId("sam")
    null_mem = NullPeopleMemory()
    null_mem.remember(alex, "ignored", "s1")
    assert null_mem.context(alex, "x") == ""
    assert null_mem.search(alex, "ignored") == []
    assert null_mem.forget(alex, "ignored") == 0

    mem = StoragePeopleMemory(MemoryStorage())
    mem.remember(alex, "Alex drinks matcha", "s1")
    assert "matcha" in mem.context(alex, "tea")
    assert "matcha" not in mem.context(sam, "tea")
    assert mem.search(alex, "matcha") == ["Alex drinks matcha"]
    assert mem.forget(alex, "matcha") == 1
    assert mem.search(alex, "matcha") == []

    fake = FakeContainerClient()
    remote = AzureBlobStorage(
        "https://acme.blob.core.windows.net",
        "onmysayso-memory",
        "zones/work",
        local_cache=tmp_path / "r.sqlite",
        container_client_factory=lambda: fake,
    )
    with pytest.raises(ValueError):
        StoragePeopleMemory(remote, allow_person_private=True)


# --------------------------------------------------------------------------------------------- Optional extra isolation

def test_core_modules_import_without_azure_or_crypto_extras(monkeypatch: pytest.MonkeyPatch) -> None:
    blocked = (
        "azure",
        "azure.identity",
        "azure.storage",
        "azure.storage.blob",
        "cryptography",
        "cryptography.hazmat",
        "cryptography.hazmat.primitives",
        "cryptography.hazmat.primitives.ciphers",
        "cryptography.hazmat.primitives.ciphers.aead",
    )
    for mod_name in blocked:
        monkeypatch.setitem(sys.modules, mod_name, None)

    targets = (
        "onmysayso_memory.storage_crypto",
        "onmysayso_memory.storage",
        "onmysayso_memory.storage_azure",
        "onmysayso_memory.zones",
        "onmysayso_memory.honcho_import",
        "onmysayso_memory.seed",
    )
    for mod_name in targets:
        monkeypatch.delitem(sys.modules, mod_name, raising=False)
    for mod_name in targets:
        imported = importlib.import_module(mod_name)
        assert imported is not None


def test_encrypted_storage_forget_by_id_and_words_only_deletes_selected_note() -> None:
    pytest.importorskip("cryptography", reason="encryption is an extra: onmysayso-memory[crypto]; the whole workspace has it")
    key = b"\x01" * 32
    enc = EncryptedStorage(MemoryStorage(), AesGcmCipher(key))
    id1 = enc.append(ev("dentist appointment Tuesday", person="alex", session="s1", ts=100.0))
    id2 = enc.append(ev("dentist phone number 555", person="alex", session="s1", ts=200.0))
    assert enc.tombstone(event_ids=[id1], person="alex", query="dentist") == 1
    assert [e.text for e in enc.search("dentist", person="alex")] == ["dentist phone number 555"]
    assert id2 is not None


def test_azure_append_indexes_immediately_and_preserves_raw_transcript_and_visibility(tmp_path: Any) -> None:
    fake = FakeContainerClient()
    store = AzureBlobStorage(
        "https://acme.blob.core.windows.net",
        "onmysayso-memory",
        "zones/work",
        local_cache=tmp_path / "immediate.sqlite",
        container_client_factory=lambda: fake,
        writer_id="w1",
    )
    store.append(Event(
        session_id="s1",
        said_by="alex",
        kind="utterance",
        text="cleaned text",
        raw_transcript="original spoken words",
        visibility="household",
        ts=1_700_000_000.0,
    ))
    rows = store.scan(person="alex")
    assert len(rows) == 1
    assert rows[0].raw_transcript == "original spoken words"
    assert rows[0].visibility == "household"
