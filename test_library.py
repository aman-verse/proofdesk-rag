import os
from datetime import date, timedelta
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

import rag
from app import app
from library import LibraryStore


@pytest.fixture
def settings(tmp_path, monkeypatch):
    monkeypatch.setenv("PROOFDESK_DATA", str(tmp_path))
    monkeypatch.delenv("QDRANT_URL", raising=False)
    monkeypatch.delenv("PROOFDESK_DATABASE_URL", raising=False)
    if os.getenv("TEST_POSTGRES"):
        import pgserver

        server = pgserver.get_server(tmp_path / "pg", cleanup_mode="stop")
        monkeypatch.setenv("PROOFDESK_DATABASE_URL", server.get_uri())
    yield
    if os.getenv("TEST_POSTGRES"):
        server.cleanup()


question = "Where is data hosted?"


def save(client, name, city):
    return client.post(
        "/review",
        headers={"X-ProofDesk": "save"},
        data={"questions": question, "dates": '[""]', "save_as": name},
        files={"files": ("policy.txt", f"Data is hosted in {city}.".encode())},
    )


def test_restart_and_delete(settings):
    with TestClient(app) as client:
        key = save(client, "Europe", "Madrid").json()["library_id"]
        assert save(client, "Europe", "Paris").status_code == 409
        other = save(client, "Asia", "Tokyo").json()["library_id"]
    with TestClient(app) as client:
        assert len(client.get("/libraries").json()["libraries"]) == 2
        with patch("rag.embed", wraps=rag.embed) as embed:
            res = client.post(
                "/review", data={"questions": question, "library_id": key}
            )
            assert "Madrid" in res.json()["rows"][0]["answer"]
            embed.assert_called_once_with([question])
        assert client.delete("/libraries/" + key).status_code == 200
        assert (
            client.post(
                "/review", data={"questions": question, "library_id": key}
            ).status_code
            == 404
        )
        assert client.delete("/libraries/" + key).status_code == 404
        assert len(app.state.store.client.get_collections().collections) == 1
        assert (
            "Tokyo"
            in client.post(
                "/review", data={"questions": question, "library_id": other}
            ).json()["rows"][0]["answer"]
        )


def test_expiry_filter(tmp_path):
    catalog = LibraryStore(tmp_path)
    try:
        idx = rag.Index(
            rag.ingest("old.txt", b"Data is hosted in London.")
            + rag.ingest("new.txt", b"Data is hosted in Rome.")
        )
        yesterday = (date.today() - timedelta(days=1)).isoformat()
        key = catalog.save(
            "Mixed", idx, {"old.txt": yesterday, "new.txt": date.today().isoformat()}
        )
        loaded, expired = catalog.open(key)
        assert expired == ["old.txt"]
        assert [h["source"] for h in loaded.search(question)] == ["new.txt"]
        stale = catalog.save("Old", idx, {"old.txt": yesterday, "new.txt": yesterday})
        with pytest.raises(ValueError, match="expired"):
            catalog.open(stale)
    finally:
        catalog.close()


def test_failed_index_is_invisible(tmp_path):
    catalog = LibraryStore(tmp_path)
    try:
        idx = rag.Index(rag.ingest("policy.txt", b"Data is hosted in Madrid."))
        with (
            patch.object(catalog.client, "upsert", side_effect=RuntimeError("Failed")),
            pytest.raises(RuntimeError),
        ):
            catalog.save("Broken", idx, {})
        assert not catalog.list()
        assert not catalog.client.get_collections().collections
    finally:
        catalog.close()


def test_upload_is_temporary_by_default(settings):
    with TestClient(app) as client:
        data = {"questions": question, "dates": '[""]'}
        files = {"files": ("a.txt", b"Data is hosted in Paris.")}
        assert client.post("/review", data=data, files=files).status_code == 200
        assert (
            client.post(
                "/review", data={**data, "save_as": "Unexpected"}, files=files
            ).status_code
            == 403
        )
        assert not client.get("/libraries").json()["libraries"]
