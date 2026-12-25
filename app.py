import csv
import json
from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from rag import Index, ingest

app = FastAPI(title="ProofDesk")
root = Path(__file__).parent
app.mount("/static", StaticFiles(directory=root / "static"), name="static")
sample = root / "sample"


@app.get("/")
def home():
    return FileResponse(root / "static/index.html")


@lru_cache
def demo_index():
    return Index(
        [
            c
            for path in sorted(sample.glob("*.txt"))
            if not path.name.startswith("Legacy")
            for c in ingest(path.name, path.read_bytes())
        ]
    )


@app.get("/demo")
def demo():
    with (sample / "questions.csv").open() as file:
        return {
            "questions": [r["question"] for r in csv.DictReader(file)],
            "sources": [p.name for p in sorted(sample.glob("*.txt"))],
        }


@app.post("/review")
def review(
    questions: str = Form(),
    demo: bool = Form(False),
    dates: str = Form("[]"),
    files: Annotated[list[UploadFile] | None, File()] = None,
):
    lines = [q.strip() for q in questions.splitlines() if q.strip()]
    if not 1 <= len(lines) <= 25 or any(len(q) > 400 for q in lines):
        raise HTTPException(422, "Enter 1–25 questions, each up to 400 characters.")
    if demo:
        index = demo_index()
        excluded = ["Legacy controls.txt"]
    else:
        if not files or len(files) > 8:
            raise HTTPException(422, "Select 1–8 documents.")
        chunks = []
        excluded = []
        try:
            expiry = json.loads(dates)
            if not isinstance(expiry, list) or len(expiry) != len(files):
                raise ValueError("Invalid dates.")
            for f, end in zip(files, expiry):
                if end and date.fromisoformat(end) < date.today():
                    excluded.append(f.filename)
                    continue
                chunks.extend(ingest(f.filename or "", f.file.read(5000001)))
        except Exception as exc:
            raise HTTPException(
                422,
                "Check the dates and files. Use UTF-8 text or unencrypted, searchable PDFs up to 60 pages and 5 MB each.",
            ) from exc
        if not 1 <= len(chunks) <= 500:
            raise HTTPException(422, "Provide 1–500 passages from unexpired documents.")
        index = Index(chunks)
    return {
        "rows": [index.answer(q) for q in lines],
        "excluded": excluded,
        "count": len(index.chunks),
    }
