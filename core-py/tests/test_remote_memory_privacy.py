"""Exercise the core memory boundary with a remote-storage adapter."""

import sys
from pathlib import Path

from onmysayso_memory.memory import Event, MemoryPolicy, Viewer
from onmysayso_memory.storage_azure import AzureBlobStorage

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from household.authority import access_for_turn
from household.memory_view import ConnectionHistory, memory_for_turn


def test_child_guest_and_private_turns_never_upload(tmp_path):
    class Container:
        def __init__(self):
            self.uploads = []

        def upload_blob(self, name, data, *, overwrite=False):
            self.uploads.append(name)

    remote = Container()
    storage = AzureBlobStorage(
        "https://acme.blob.core.windows.net", "onmysayso-memory", "zones/work",
        local_cache=tmp_path / "cache.sqlite", container_client_factory=lambda: remote,
    )
    policy = MemoryPolicy(storage)
    try:
        def attempt(ceiling, *, guest=False, no_store=False, visibility="household"):
            access = access_for_turn(ceiling=ceiling, user="person", guest_hint=guest)
            view = memory_for_turn(policy, ConnectionHistory(), unsure_whose=False, session_id="s", access=access,
                                   no_store=no_store, guest=guest)
            view.append(Event(session_id="s", said_by="person", kind="utterance", text="sample",
                              visibility=visibility))
            policy.flush()

        attempt("child")
        attempt("adult", guest=True)
        attempt("adult", no_store=True)
        attempt("adult", visibility="person")
        assert remote.uploads == []
        attempt("adult")
        assert len(remote.uploads) == 1
    finally:
        policy.close()


def test_private_turns_never_send_the_words_to_a_remote_search():
    class Backend:
        name = "fake"

        def __init__(self, remote):
            self.remote, self.queries = remote, []

        def capabilities(self):
            return {"remote": self.remote}

        def search(self, query, viewer, scope="person", limit=5, session_id=None):
            self.queries.append(query)
            return []

        def append(self, event):
            pass

        def profile(self, viewer, max_chars=1500):
            return ""

    access = access_for_turn(ceiling="adult", user="person", guest_hint=False)
    for remote, private, no_store, asked in ((True, True, False, 0), (True, False, True, 0), (True, False, False, 1),
                                             (False, True, False, 1)):
        backend = Backend(remote)
        policy = MemoryPolicy(backend)
        try:
            view = memory_for_turn(policy, ConnectionHistory(), unsure_whose=False, session_id="s", access=access,
                                   no_store=no_store, guest=False, private=private)
            view.search("something said aloud", Viewer("person", local=True, guest=False))
            assert len(backend.queries) == asked, (remote, private, no_store)
        finally:
            policy.close()
