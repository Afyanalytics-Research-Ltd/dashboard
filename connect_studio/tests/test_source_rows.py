"""GET /connect/api/sources/<id>/rows/ — every row of a source table as NDJSON, for pipelines."""

import json
import tempfile
from pathlib import Path
from unittest import mock

from django.contrib.auth import get_user_model
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import Client, TestCase, override_settings

from .fixtures import make_hmis

User = get_user_model()
TMP = tempfile.mkdtemp()
TOKEN = "t" * 40


@override_settings(MEDIA_ROOT=TMP)
class SourceRowsTests(TestCase):
    def setUp(self):
        self.admin = User.objects.create_superuser("rowsadmin", "a@example.com", "pw")
        self.client.force_login(self.admin)
        r = self.client.post("/connect/api/sources/", data=json.dumps({"kind": "sqlite", "name": "hmis"}),
                             content_type="application/json")
        self.sid = r.json()["source"]["id"]
        hmis = make_hmis(Path(tempfile.mkdtemp()) / "h.sqlite").read_bytes()
        r = self.client.post(f"/connect/api/sources/{self.sid}/files/", {"files": SimpleUploadedFile("hmis.sqlite", hmis)})
        self.assertEqual(r.status_code, 201, r.content)
        self.url = f"/connect/api/sources/{self.sid}/rows/"

    @staticmethod
    def lines(resp):
        return [json.loads(x) for x in b"".join(resp.streaming_content).decode().splitlines() if x]

    def test_superuser_reads_every_row_with_end_marker(self):
        r = self.client.get(self.url, {"table": "patients"})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r["Content-Type"], "application/x-ndjson")
        out = self.lines(r)
        self.assertEqual(out[-1], {"__end__": True, "rows": 3})
        self.assertEqual([row["surname"] for row in out[:-1]], ["Murono", "Doe", "Juma"])

    def test_columns_subset(self):
        out = self.lines(self.client.get(self.url, {"table": "visits", "columns": "id,status"}))
        self.assertEqual(out[0], {"id": 1, "status": "served"})

    def test_service_token_without_session(self):
        anon = Client()
        with mock.patch.dict("os.environ", {"CONNECT_STUDIO_SERVICE_TOKEN": TOKEN}):
            r = anon.get(self.url, {"table": "departments"}, HTTP_AUTHORIZATION=f"Bearer {TOKEN}")
            self.assertEqual(r.status_code, 200)
            self.assertEqual(self.lines(r)[-1], {"__end__": True, "rows": 2})
            self.assertEqual(anon.get(self.url, {"table": "departments"}, HTTP_AUTHORIZATION="Bearer wrong").status_code, 401)
        self.assertEqual(anon.get(self.url, {"table": "departments"}).status_code, 401)

    def test_short_or_unset_token_never_authenticates(self):
        anon = Client()
        with mock.patch.dict("os.environ", {"CONNECT_STUDIO_SERVICE_TOKEN": "short"}):
            self.assertEqual(anon.get(self.url, {"table": "departments"}, HTTP_AUTHORIZATION="Bearer short").status_code, 401)
        with mock.patch.dict("os.environ", {"CONNECT_STUDIO_SERVICE_TOKEN": ""}):
            self.assertEqual(anon.get(self.url, {"table": "departments"}, HTTP_AUTHORIZATION="Bearer ").status_code, 401)

    def test_non_superuser_forbidden(self):
        User.objects.create_user("plain", "p@example.com", "pw")
        c = Client()
        c.login(username="plain", password="pw")
        self.assertEqual(c.get(self.url, {"table": "patients"}).status_code, 403)

    def test_missing_table_param_and_unknown_table(self):
        self.assertEqual(self.client.get(self.url).status_code, 400)
        out = self.lines(self.client.get(self.url, {"table": "no_such_table"}))
        self.assertEqual(len(out), 1)
        self.assertIn("__error__", out[0])

    def test_post_not_allowed(self):
        self.assertEqual(self.client.post(self.url, {"table": "patients"}).status_code, 405)
