from io import BytesIO

import pytest
from fastapi.testclient import TestClient
from reportlab.pdfgen.canvas import Canvas

import rag
from app import app, demo, demo_index

client = TestClient(app)


def test_pdf_pages():
    data = BytesIO()
    pdf = Canvas(data)
    for text in ["One", "Two"]:
        pdf.drawString(72, 720, text)
        pdf.showPage()
    pdf.save()
    assert [(c.page, c.text) for c in rag.ingest("policy.pdf", data.getvalue())] == [
        (1, "One"),
        (2, "Two"),
    ]


def test_split():
    chunks = rag.ingest("long.txt", " ".join(map(str, range(230))).encode())
    assert len(chunks) == 3
    assert chunks[0].text.split()[-20:] == chunks[1].text.split()[:20]


def test_conflicts():
    assert rag.conflict(
        "We do train models on customer data.",
        "We do not train models on customer data.",
    )
    assert not rag.conflict(
        "We store logs for 30 days.", "Backups expire after 14 days."
    )


def test_bad_citation(monkeypatch):
    monkeypatch.setattr(rag, "generate", lambda q, c: "We train models.")
    assert (
        rag.draft("Training?", "We never train models.")[0] == "We never train models."
    )


def test_fusion():
    assert rag.fuse([0.0, 2.0, 1.0], [2.0, 0.0, 1.0]).most_common(1)[0][0] == 2


def test_demo():
    rows = [demo_index().answer(q) for q in demo()["questions"]]
    assert [r["status"] for r in rows] == [
        "Draft",
        "Conflict",
        "Draft",
        "Draft",
        "Gap",
        "Draft",
        "Gap",
    ]
    assert len(rows[1]["citations"]) == 2
    for r in rows:
        if r["answer"]:
            assert r["answer"] in r["hits"][r["citations"][0]]["text"]
        assert not any(h["source"].startswith("Legacy") for h in r["hits"])


def test_upload():
    res = client.post(
        "/review",
        data={"questions": "Where is data hosted?", "dates": '["2001-01-01",""]'},
        files=[
            ("files", ("old.txt", b"Data is hosted in London.")),
            ("files", ("new.txt", b"Data is hosted in Madrid.")),
        ],
    )
    assert res.status_code == 200
    assert res.json()["excluded"] == ["old.txt"]
    assert "Madrid" in res.json()["rows"][0]["answer"]


@pytest.mark.parametrize(
    "name,data", [("bad.pdf", b"fake"), ("empty.txt", b""), ("bad.exe", b"data")]
)
def test_invalid(name, data):
    with pytest.raises(ValueError):
        rag.ingest(name, data)
