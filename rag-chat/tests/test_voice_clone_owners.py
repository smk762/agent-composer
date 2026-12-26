"""A voice clone is its maker's: other users can't list, use, replace, download or delete it, and admins can.

The engine stand-in keeps clones in memory and, like echo, sees every rag-chat user as one consumer, so nothing but
rag-chat's own check separates them. Requests enter through the routes, as users with a real AuthContext.
"""

import importlib.util
import re
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx
import sqlalchemy as sa
from alembic.migration import MigrationContext
from alembic.operations import Operations
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient
from sqlalchemy.exc import OperationalError

from app import auth, voice_owners
from app.db import get_db
from app.models.orm import VoiceCloneOwner
from app.models.schemas import AuthContext
from app.routers import voice
from tests.clone_db import CloneDb

XTTS, MISO = "https://xtts.example", "https://miso.example"
ENGINES = {"xtts": XTTS, "miso": MISO}
CLIP = {"audio": ("a.wav", b"RIFF0000", "audio/wav")}
ZIP = {"archive": ("v.zip", b"PK", "application/zip")}
SYNTH = ("/api/voice/synthesise", "/api/voice/synthesise/stream", "/api/voice/synthesise/pcm")
_RealAsyncClient = httpx.AsyncClient


def _key(cid: str) -> str:
    return f"voice_clones/{cid}/prompt.pt"


class _Base(unittest.TestCase):
    def setUp(self) -> None:
        self.db = CloneDb(self)
        self.stored = {XTTS: {}, MISO: {}}  # engine -> companion id -> who last wrote it (the voice name)
        self.requests: list[httpx.Request] = []
        self.list_status = 200
        self.down: set[str] = set()
        self.unlisted: set[str] = set()  # stored, but left out of the list (echo can't read its meta.json)
        self.create_answer = None  # after storing: an exception to raise or a response to send

        def as_user(request: Request) -> AuthContext:
            return AuthContext(user_id=request.headers["x-test-user"], via="apikey")

        app = FastAPI()
        app.include_router(voice.router)
        app.dependency_overrides[get_db] = self.db.get_db
        app.dependency_overrides[auth.require_user] = as_user
        self.client = TestClient(app)
        engine = self

        class _Client(_RealAsyncClient):
            def __init__(self, *a, **kw):
                kw["transport"] = httpx.MockTransport(engine._engine)
                super().__init__(*a, **kw)

        for p in (
            patch.object(auth, "RAG_CHAT_ADMIN_USERS", frozenset({"root"})),
            patch.object(voice, "TTS_ENGINES", ENGINES),
            patch.object(voice, "TTS_DEFAULT_ENGINE", "xtts"),
            patch.object(voice, "XTTS_TTS_URL", ""),  # no GPU lease in these tests
            patch.object(voice, "VOICE_S3_REHOST", False),
            patch.object(voice, "_tts_base", lambda e: ENGINES.get(e or "xtts", XTTS)),
            patch.object(voice, "tts_engine_chain",
                         lambda e: [(e, ENGINES[e])] if e else [("xtts", XTTS), ("miso", MISO)]),
            patch.object(voice.httpx, "AsyncClient", _Client),
        ):
            p.start()
            self.addCleanup(p.stop)

    def _engine(self, req: httpx.Request) -> httpx.Response:
        self.requests.append(req)
        base = f"{req.url.scheme}://{req.url.host}"
        if base in self.down:
            raise httpx.ConnectError("down")
        store, path = self.stored[base], req.url.path
        if path == "/clones":
            return httpx.Response(self.list_status, json={"clones": [
                {"companion_id": c, "voice_clone_id": _key(c), "name": n} for c, n in store.items() if c not in self.unlisted]})
        if path in ("/clone-voice", "/clones/import"):
            field = re.search(rb'name="companion_id"\r\n\r\n([^\r]*)', req.content)
            name = re.search(rb'name="voice_name"\r\n\r\n([^\r]*)', req.content)
            cid = field.group(1).decode() or "from-archive"
            if path == "/clones/import" and cid in store:
                return httpx.Response(409, json={"error": "exists"})
            if isinstance(self.create_answer, httpx.Response):
                return self.create_answer
            store[cid] = name.group(1).decode()
            if self.create_answer:
                raise self.create_answer
            return httpx.Response(200, json={"companion_id": cid, "voice_clone_id": _key(cid)})
        if m := re.fullmatch(r"/clones/([^/]+)(/download)?", path):
            if m[1] not in store:
                # Miso's delete also matches the id against clone names.
                named = [c for c, n in store.items() if n == m[1]] if req.method == "DELETE" else []
                if not named:
                    return httpx.Response(404, json={"error": "Voice clone not found"})
                m = (None, named[0], m[2])
            if req.method == "DELETE":
                del store[m[1]]
            return httpx.Response(200, json={"deleted": True})
        if path.endswith("/stream"):
            return httpx.Response(200, content=b"\0" * 8)
        return httpx.Response(200, json={"audio_url": "", "duration": 1.0})

    def _as(self, user: str, method: str, path: str, **kw) -> httpx.Response:
        return self.client.request(method, path, headers={"x-test-user": user}, **kw)

    def _create(self, user: str, name: str = "Alice", **data) -> httpx.Response:
        return self._as(user, "POST", "/api/voice/clone", files=CLIP, data={"voice_name": name, **data})

    def _listed(self, user: str, engine: str = "xtts") -> list:
        r = self._as(user, "GET", f"/api/voice/clones?engine={engine}")
        self.assertEqual(r.status_code, 200, r.text)
        return [c["companion_id"] for c in r.json()["clones"]]


class OwnerTests(_Base):
    def test_the_maker_owns_the_clone_and_can_do_everything_with_it(self) -> None:
        self.assertEqual(self._create("ann").status_code, 200)
        self.assertEqual(self.db.owners(), {("xtts", "alice"): "ann"})
        self.assertEqual(self._listed("ann"), ["alice"])
        for route in SYNTH:
            for clone_id in ("alice", _key("alice")):
                r = self._as("ann", "POST", route, json={"text": "hi", "voice_clone_id": clone_id})
                self.assertEqual(r.status_code, 200, r.text)
                self.assertNotIn("error", r.text)
        self.assertEqual(self._as("ann", "GET", "/api/voice/clones/alice/download").status_code, 200)
        self.assertEqual(self._create("ann").status_code, 409)
        self.assertEqual(self._create("ann", replace="true").status_code, 200)
        self.assertEqual(self._as("ann", "DELETE", "/api/voice/clones/alice").status_code, 200)
        self.assertEqual((self.stored[XTTS], self.db.owners()), ({}, {}))

    def test_an_import_belongs_to_its_importer_under_the_id_the_engine_chose(self) -> None:
        self.assertEqual(self._as("ann", "POST", "/api/voice/clones/import", files=ZIP).status_code, 200)
        self.assertEqual(self.db.owners(), {("xtts", "from-archive"): "ann"})
        self.assertEqual(self._as("bob", "POST", "/api/voice/clones/import", files=ZIP).status_code, 409)
        self.assertEqual(self.db.owners(), {("xtts", "from-archive"): "ann"})


class OtherUserTests(_Base):
    def setUp(self) -> None:
        super().setUp()
        self.stored[XTTS] = {"alice": "Ann's", "old": "Before owners"}
        self.db.own("xtts", "alice", "ann")

    def test_another_users_and_an_unowned_clone_look_missing(self) -> None:
        self.assertEqual(self._listed("bob"), [])
        self.requests.clear()
        for cid in ("alice", "old", "never-made"):
            with self.subTest(cid):
                answers = [
                    self._as("bob", "GET", f"/api/voice/clones/{cid}/download"),
                    self._as("bob", "DELETE", f"/api/voice/clones/{cid}"),
                    *(self._as("bob", "POST", route, json={"text": "hi", "voice_clone_id": i})
                      for route in SYNTH for i in (cid, _key(cid))),
                ]
                self.assertEqual({(r.status_code, r.text) for r in answers},
                                 {(404, '{"detail":"Voice clone not found"}')})
        self.assertEqual(self.requests, [])  # the engine is never asked
        self.assertIn("alice", self.stored[XTTS])

    def test_an_id_in_a_form_rag_chat_cannot_read_is_refused(self) -> None:
        # Miso strips the id, so " alice" would reach Ann's clone.
        for cid in (" alice", "alice\n", "voice_clones/alice", "voice_clones/bob/../alice/prompt.pt", "../alice"):
            r = self._as("bob", "POST", SYNTH[0], json={"text": "hi", "voice_clone_id": cid})
            self.assertEqual(r.status_code, 404, cid)
        self.assertEqual(self.requests, [])

    def test_another_users_clone_cannot_be_replaced(self) -> None:
        for flag in ("false", "true"):
            for cid in ("alice", "old"):
                r = self._create("bob", "Bob's", companion_id=cid, replace=flag)
                self.assertEqual(r.status_code, 403, r.text)
        self.assertEqual(self.stored[XTTS], {"alice": "Ann's", "old": "Before owners"})
        self.assertEqual(self.db.owners(), {("xtts", "alice"): "ann"})

    def test_an_unreadable_clone_list_closes_create_to_all_but_the_owner_and_admins(self) -> None:
        self.list_status = 500
        self.assertEqual(self._create("bob", companion_id="alice", replace="true").status_code, 503)
        self.assertEqual(self._create("bob", companion_id="new").status_code, 503)
        self.assertEqual(self._create("ann", companion_id="alice", replace="true").status_code, 200)
        self.assertEqual(self._create("root", companion_id="new").status_code, 200)

    def test_an_owned_clone_the_list_leaves_out_is_still_its_owners(self) -> None:
        self.unlisted = {"alice"}
        self.assertEqual(self._create("bob", "Bob's", companion_id="alice", replace="true").status_code, 403)
        self.assertEqual(self._create("root", companion_id="alice").status_code, 409)
        self.assertEqual(self.stored[XTTS]["alice"], "Ann's")
        self.assertEqual(self.db.owners(), {("xtts", "alice"): "ann"})
        self.assertEqual(self._as("ann", "DELETE", "/api/voice/clones/alice").status_code, 200)
        self.assertNotIn("alice", self.stored[XTTS])

    def test_an_unowned_clone_the_list_leaves_out_stays_the_admins(self) -> None:
        self.unlisted = {"old"}
        for flag in ("false", "true"):
            r = self._create("bob", "Bob's", companion_id="old", replace=flag)
            self.assertEqual(r.status_code, 403, r.text)
        self.assertEqual(self._create("root", companion_id="old").status_code, 409)
        self.assertEqual(self.stored[XTTS]["old"], "Before owners")
        self.assertEqual(self.db.owners(), {("xtts", "alice"): "ann"})
        self.assertEqual(self._create("root", "Root's", companion_id="old", replace="true").status_code, 200)

    def test_a_token_the_engine_refuses_while_the_name_is_checked_is_a_502(self) -> None:
        real = self._engine
        self._engine = lambda q: httpx.Response(401) if q.url.path.endswith("/download") else real(q)
        r = self._create("bob", companion_id="new")
        self.assertEqual((r.status_code, "clone token" in r.text), (502, True), r.text)
        self.assertNotIn("new", self.stored[XTTS])

    def test_an_engine_that_cannot_say_an_unlisted_clone_is_gone_keeps_it_its_owners(self) -> None:
        self.unlisted = {"alice"}

        async def unsure(*a):
            return None

        with patch.object(voice, "_clone_stored", unsure):
            self.assertEqual(self._create("bob", companion_id="alice").status_code, 503)
            self.assertEqual(self._as("ann", "DELETE", "/api/voice/clones/alice").status_code, 503)
        self.assertEqual(self.stored[XTTS]["alice"], "Ann's")
        self.assertEqual(self.db.owners(), {("xtts", "alice"): "ann"})

    def test_speech_without_a_clone_needs_no_owner(self) -> None:
        for route in SYNTH:
            self.assertEqual(self._as("bob", "POST", route, json={"text": "hi"}).status_code, 200)


class EngineTests(_Base):
    def test_a_fallback_never_speaks_in_someone_elses_clone_of_the_same_id(self) -> None:
        self.stored = {XTTS: {"alice": "Ann's"}, MISO: {"alice": "Bob's"}}
        self.db.own("xtts", "alice", "ann")
        self.db.own("miso", "alice", "bob")
        self.down = {XTTS}
        r = self._as("ann", "POST", SYNTH[0], json={"text": "hi", "voice_clone_id": "alice"})
        self.assertEqual(r.status_code, 503, r.text)
        self.assertEqual({q.url.host for q in self.requests}, {"xtts.example"})
        self.assertEqual(self._as("bob", "POST", SYNTH[0], json={"text": "hi", "voice_clone_id": "alice"}).status_code, 200)

    def test_owning_it_on_one_engine_gives_nothing_on_another(self) -> None:
        self.stored = {XTTS: {"alice": "Ann's"}, MISO: {"alice": "Bob's"}}
        self.db.own("miso", "alice", "bob")
        self.assertEqual(self._as("bob", "DELETE", "/api/voice/clones/alice?engine=xtts").status_code, 404)
        self.assertEqual(self._as("bob", "DELETE", "/api/voice/clones/alice?engine=miso").status_code, 200)
        self.assertEqual(self.stored, {XTTS: {"alice": "Ann's"}, MISO: {}})


class StaleRowTests(_Base):
    """A clone deleted on the engine itself leaves its owner's row behind."""

    def test_a_gone_clones_id_can_be_taken_and_changes_hands(self) -> None:
        self.db.own("xtts", "alice", "ann")
        self.assertEqual(self._create("bob").status_code, 200)
        self.assertEqual(self.db.owners(), {("xtts", "alice"): "bob"})
        self.assertEqual(self._listed("ann"), [])

    def test_a_gone_clone_does_not_reach_another_of_that_name(self) -> None:
        self.db.own("xtts", "alice", "ann")
        self.stored[XTTS] = {"bobs": "alice"}  # Bob's clone is named "alice", which the engine would match
        self.assertEqual(self._as("ann", "DELETE", "/api/voice/clones/alice").status_code, 404)
        self.assertEqual(self.stored[XTTS], {"bobs": "alice"})
        self.assertEqual(self.db.owners(), {})

    def test_delete_needs_a_readable_list(self) -> None:
        self.db.own("xtts", "alice", "ann")
        self.stored[XTTS] = {"alice": "Ann's"}
        self.list_status = 500
        self.assertEqual(self._as("ann", "DELETE", "/api/voice/clones/alice").status_code, 503)
        self.assertEqual(self.stored[XTTS], {"alice": "Ann's"})


class AdminTests(_Base):
    def test_an_admin_reaches_every_clone(self) -> None:
        self.stored[XTTS] = {"alice": "Ann's", "old": "Before owners"}
        self.db.own("xtts", "alice", "ann")
        self.assertEqual(self._listed("root"), ["alice", "old"])
        for cid in ("alice", "old"):
            self.assertEqual(self._as("root", "GET", f"/api/voice/clones/{cid}/download").status_code, 200)
            for route in SYNTH:
                r = self._as("root", "POST", route, json={"text": "hi", "voice_clone_id": cid})
                self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(self._as("root", "DELETE", "/api/voice/clones/old").status_code, 200)

    def test_replacing_a_users_clone_leaves_it_theirs(self) -> None:
        self.stored[XTTS] = {"alice": "Ann's"}
        self.db.own("xtts", "alice", "ann")
        self.assertEqual(self._create("root", replace="true").status_code, 200)
        self.assertEqual(self.db.owners(), {("xtts", "alice"): "ann"})


class RecordFailureTests(_Base):
    def test_a_clone_stored_after_a_timeout_is_its_makers(self) -> None:
        self.create_answer = httpx.ReadTimeout("slow")
        self.assertEqual(self._create("ann").status_code, 504)
        self.create_answer = None
        self.assertEqual(self._listed("ann"), ["alice"])
        self.assertEqual(self._create("bob", replace="true").status_code, 403)
        self.assertEqual(self._create("ann", replace="true").status_code, 200)

    def test_a_refused_create_leaves_no_owner(self) -> None:
        self.create_answer = httpx.Response(422, json={"error": "too short"})
        self.assertEqual(self._create("ann").status_code, 422)
        self.assertEqual(self.db.owners(), {})
        self.create_answer, self.stored[XTTS] = httpx.Response(503, json={"error": "loading"}), {"alice": "Ann's"}
        self.db.own("xtts", "alice", "ann")
        self.assertEqual(self._create("ann", replace="true").status_code, 503)
        self.assertEqual(self.db.owners(), {("xtts", "alice"): "ann"})  # a refused replace keeps the owner

    def test_a_server_error_after_storing_keeps_the_maker_as_owner(self) -> None:
        # pack-agent-composer-7c1de68243: a 500 can come after the voice was written, and dropping the owner then
        # left the maker's own voice to admins only.
        for status in (408, 500, 503):
            with self.subTest(status=status):
                self.create_answer = httpx.HTTPStatusError(
                    "late", request=httpx.Request("POST", XTTS), response=httpx.Response(status))
                self.assertGreaterEqual(self._create("ann", companion_id=f"v{status}").status_code, 400)
                self.create_answer = None
                self.assertIn(f"v{status}", self._listed("ann"))
                self.assertEqual(self._create("bob", companion_id=f"v{status}", replace="true").status_code, 403)

    def test_an_id_the_engine_chose_is_the_only_one_recorded(self) -> None:
        self.create_answer = httpx.Response(200, json={"voice_clone_id": "x9"})
        self.assertEqual(self._create("ann").status_code, 200)
        self.assertEqual(self.db.owners(), {("xtts", "x9"): "ann"})

    def test_the_last_writer_owns_the_voice_even_if_an_import_landed_meanwhile(self) -> None:
        real = self._engine

        def engine(req):
            answer = real(req)
            if req.url.path == "/clone-voice":
                self.db._run("UPDATE voice_clone_owners SET user_id = 'ann'")
            return answer

        self._engine = engine
        self.assertEqual(self._create("bob").status_code, 200)
        self.assertEqual(self.db.owners(), {("xtts", "alice"): "bob"})

    def test_an_owner_that_cannot_be_saved_is_reported(self) -> None:
        async def broken(*a):
            raise OperationalError("INSERT", {}, Exception("db-host refused"))

        with patch.object(voice_owners, "set_owner", broken), self.assertLogs("rag-chat", level="ERROR"):
            made = self._create("ann")
            self.assertEqual(self.stored[XTTS], {})  # no clone without an owner
            imported = self._as("ann", "POST", "/api/voice/clones/import", files=ZIP)
        self.assertEqual((made.status_code, imported.status_code), (503, 503))
        self.assertIn("no clone was made", made.json()["detail"])
        self.assertIn("ask an admin", imported.json()["detail"])
        self.assertNotIn("db-host", made.text + imported.text)


class LateCloneTests(_Base):
    """Ann's create times out before the engine stores it. Until it can no longer land, the id stays hers: whoever took
    it would end up owning her voice."""

    def setUp(self) -> None:
        super().setUp()
        self._time_out("ann")

    def _time_out(self, user: str) -> None:
        self.create_answer = httpx.ReadTimeout("slow")
        self.assertEqual(self._create(user, name="Alice").status_code, 504)
        self.create_answer = None
        del self.stored[XTTS]["alice"]  # still being made

    def _lands(self) -> None:
        self.stored[XTTS]["alice"] = "Ann's"

    def _assert_anns(self) -> None:
        self.assertEqual(self.db.owners(), {("xtts", "alice"): "ann"})
        self.assertEqual((self._listed("ann"), self._listed("bob")), (["alice"], []))

    def test_nobody_else_can_take_the_id_before_it_lands(self) -> None:
        for user in ("bob", "root"):
            for replace in ("false", "true"):
                if (user, replace) == ("root", "true"):
                    continue  # an admin's replace leaves the clone its owner's (AdminTests)
                r = self._create(user, replace=replace)
                self.assertEqual(r.status_code, 403, r.text)  # the page offers to overwrite on a 409
        self.assertEqual(self.stored[XTTS], {})
        self._lands()
        self._assert_anns()

    def test_deleting_it_early_does_not_free_the_id(self) -> None:
        self.assertEqual(self._as("ann", "DELETE", "/api/voice/clones/alice").status_code, 404)
        self.assertEqual(self._create("bob").status_code, 403)
        self._lands()
        self._assert_anns()

    def test_a_second_create_of_hers_does_not_free_the_id(self) -> None:
        for answer, status in ((None, 200), (httpx.Response(422, json={"error": "too short"}), 422)):
            with self.subTest(status=status):
                self.create_answer = answer
                self.assertEqual(self._create("ann").status_code, status)
                self.create_answer = None
                if status == 200:
                    self.assertEqual(self._as("ann", "DELETE", "/api/voice/clones/alice").status_code, 200)
                self.assertEqual(self._create("bob").status_code, 403)
        self._lands()
        self._assert_anns()

    def test_an_import_cannot_take_the_id(self) -> None:
        r = self._as("bob", "POST", "/api/voice/clones/import", files=ZIP, data={"companion_id": "alice"})
        self.assertEqual(r.status_code, 403, r.text)
        self.assertEqual(self.stored[XTTS], {})
        self._lands()
        self._assert_anns()

    def test_an_import_whose_archive_names_the_id_leaves_it_to_admins(self) -> None:
        self.db._run("UPDATE voice_clone_owners SET companion_id = 'from-archive'")
        with self.assertLogs("rag-chat", level="ERROR"):
            r = self._as("bob", "POST", "/api/voice/clones/import", files=ZIP)
        self.assertEqual(r.status_code, 409, r.text)
        self.assertIn("ask an admin", r.json()["detail"])
        self.assertEqual(self.db.owners(), {("xtts", "from-archive"): voice_owners.NOBODY})
        self.assertEqual((self._listed("ann"), self._listed("bob"), self._listed("root")), ([], [], ["from-archive"]))
        # An admin's replace, refused or not, and then their delete leave the id held: Ann's create may still land.
        for answer, status in ((httpx.Response(422, json={"error": "too short"}), 422), (None, 200)):
            self.create_answer = answer
            self.assertEqual(self._create("root", companion_id="from-archive", replace="true").status_code, status)
            self.assertEqual(self.db.owners(), {("xtts", "from-archive"): voice_owners.NOBODY})
        self.assertEqual(self._as("root", "DELETE", "/api/voice/clones/from-archive").status_code, 200)
        self.assertEqual(self._create("bob", companion_id="from-archive").status_code, 403)
        self.stored[XTTS]["from-archive"] = "Ann's"
        self.assertEqual((self._listed("ann"), self._listed("bob"), self._listed("root")), ([], [], ["from-archive"]))
        self.db.expire_pending()
        del self.stored[XTTS]["from-archive"]
        self.assertEqual(self._create("bob", companion_id="from-archive").status_code, 200)
        self.assertEqual(self._listed("bob"), ["from-archive"])

    def test_a_refused_retry_does_not_give_her_a_voice_imported_meanwhile(self) -> None:
        self.db._run("UPDATE voice_clone_owners SET companion_id = 'from-archive'")
        real, imports = self._engine, []

        def engine(req):
            if req.url.path != "/clone-voice":
                return real(req)
            imports.append(self._as("bob", "POST", "/api/voice/clones/import", files=ZIP).status_code)
            return httpx.Response(422, json={"error": "too short"})

        self._engine = engine
        with self.assertLogs("rag-chat", level="ERROR"):
            self.assertEqual(self._create("ann", companion_id="from-archive").status_code, 422)
        self.assertEqual(imports, [409])
        self.assertEqual(self.db.owners(), {("xtts", "from-archive"): voice_owners.NOBODY})
        self.assertEqual((self._listed("ann"), self._listed("bob")), ([], []))
        self.assertEqual(self._as("ann", "GET", "/api/voice/clones/from-archive/download").status_code, 404)
        self.assertEqual(self._create("bob", companion_id="from-archive", replace="true").status_code, 403)

    def test_the_id_is_free_once_it_can_no_longer_land(self) -> None:
        self.db.expire_pending()
        self.assertEqual(self._create("bob").status_code, 200)
        self.assertEqual(self.db.owners(), {("xtts", "alice"): "bob"})

    def test_a_create_that_ended_holds_nothing(self) -> None:
        self.assertEqual(self._create("ann", name="Other").status_code, 200)
        self.assertEqual(self._as("ann", "DELETE", "/api/voice/clones/other").status_code, 200)
        self.assertEqual(self._create("bob", name="Other").status_code, 200)


class CliTests(unittest.TestCase):
    def setUp(self) -> None:
        self.db = db = CloneDb(self)

        class _Session:
            async def __aenter__(self):
                self.gen = db.get_db()
                return await self.gen.__anext__()

            async def __aexit__(self, *exc):
                await self.gen.aclose()

        for p in (patch("app.db.SessionLocal", _Session), patch("app.config.TTS_ENGINES", ENGINES)):
            p.start()
            self.addCleanup(p.stop)

    def test_a_clone_whose_create_may_still_land_goes_to_nobody_else(self) -> None:
        for owner in ("ann", voice_owners.NOBODY):
            with self.subTest(owner=owner), patch("builtins.print") as out:
                self.db._run("INSERT OR REPLACE INTO voice_clone_owners (engine, companion_id, user_id, pending_until) "
                             "VALUES ('xtts', 'alice', ?, '2999-01-01 00:00:00.000000')", owner)
                give = ["--engine", "xtts", "--clone", "alice", "--user"]
                with self.assertRaisesRegex(SystemExit, "2999-01-01 00:00 UTC"):
                    voice_owners.main([*give, "bob"])
                self.assertEqual(self.db.owners(), {("xtts", "alice"): owner})
                if owner:  # giving it to its maker again doesn't end the wait
                    self.assertEqual(voice_owners.main([*give, owner]), 0)
                    with self.assertRaises(SystemExit):
                        voice_owners.main([*give, "bob"])
                voice_owners.main([])
                self.assertEqual(out.call_args.args[0], f"xtts/alice: {owner or '(nobody)'}")
                self.db.expire_pending()
                self.assertEqual(voice_owners.main([*give, "bob"]), 0)
                self.assertEqual(self.db.owners(), {("xtts", "alice"): "bob"})

    def test_assigns_and_lists_owners(self) -> None:
        with patch("builtins.print") as out:
            self.assertEqual(voice_owners.main(["--engine", "xtts", "--clone", "old", "--user", "ann"]), 0)
            self.assertEqual(voice_owners.main([]), 0)
            for bad in (["--engine", "xtts"], ["--engine", "nope", "--clone", "old", "--user", "ann"],
                        ["--engine", "xtts", "--clone", "a/b", "--user", "ann"]):
                with self.assertRaises(SystemExit), patch("sys.stderr"):
                    voice_owners.main(bad)
        self.assertEqual(self.db.owners(), {("xtts", "old"): "ann"})
        self.assertEqual([c.args[0] for c in out.call_args_list], ["xtts/old: ann"] * 2)


class MigrationTests(unittest.TestCase):
    def test_migration_makes_the_table_the_orm_expects(self) -> None:
        migs = []
        for name in ("0004_voice_clone_owners", "0005_voice_clone_pending"):
            path = Path(__file__).resolve().parents[1] / "alembic" / "versions" / f"{name}.py"
            spec = importlib.util.spec_from_file_location(name, path)
            migs.append(importlib.util.module_from_spec(spec))
            spec.loader.exec_module(migs[-1])
        self.assertEqual([(m.revision, m.down_revision) for m in migs], [("0004", "0003"), ("0005", "0004")])
        with sa.create_engine("sqlite://").begin() as conn, \
                Operations.context(MigrationContext.configure(conn)):
            for mig in migs:
                mig.upgrade()
            found = sa.inspect(conn)
            table = VoiceCloneOwner.__table__
            self.assertEqual({(c["name"], c["nullable"]) for c in found.get_columns(table.name)},
                             {(c.name, c.nullable) for c in table.columns})
            self.assertEqual(found.get_pk_constraint(table.name)["constrained_columns"], ["engine", "companion_id"])
            self.assertEqual({i["name"] for i in found.get_indexes(table.name)}, {i.name for i in table.indexes})
            for mig in reversed(migs):
                mig.downgrade()
            self.assertNotIn(table.name, sa.inspect(conn).get_table_names())


if __name__ == "__main__":
    unittest.main()
