import csv
import json
import os
from contextlib import asynccontextmanager
from datetime import date
from functools import lru_cache
from pathlib import Path
from threading import Lock
from typing import Annotated

from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from library import LibraryStore
from rag import Index, ingest

root = Path(__file__).parent
store_lock = Lock()


def store():
    with store_lock:
        if not hasattr(app.state, "store"):
            app.state.store = LibraryStore(
                Path(os.getenv("PROOFDESK_DATA", root / ".proofdesk")),
                os.getenv("PROOFDESK_DATABASE_URL"),
                os.getenv("QDRANT_URL"),
            )
        return app.state.store


@asynccontextmanager
async def lifespan(app):
    yield
    if hasattr(app.state, "store"):
        app.state.store.close()
        del app.state.store


app = FastAPI(title="ProofDesk", lifespan=lifespan)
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


@app.get("/libraries")
def saved_libraries():
    catalog = store()
    return {"libraries": catalog.list(), "backend": catalog.backend}


@app.delete("/libraries/{key}")
def delete_library(key: str):
    try:
        store().delete(key)
    except KeyError as exc:
        raise HTTPException(404, "Library not found.") from exc
    return {"deleted": key}


@app.post("/review")
def review(
    questions: str = Form(),
    demo: bool = Form(False),
    dates: str = Form("[]"),
    files: Annotated[list[UploadFile] | None, File()] = None,
    library_id: str = Form(""),
    save_as: str = Form(""),
    x_proofdesk: Annotated[str | None, Header()] = None,
):
    lines = [q.strip() for q in questions.splitlines() if q.strip()]
    if not 1 <= len(lines) <= 25 or any(len(q) > 400 for q in lines):
        raise HTTPException(422, "Enter 1–25 questions, each up to 400 characters.")
    if (demo and (library_id or save_as or files)) or (
        library_id and (save_as or files)
    ):
        raise HTTPException(422, "Choose one evidence source.")
    if save_as and x_proofdesk != "save":
        raise HTTPException(403, "Explicit save required.")
    if demo:
        index = demo_index()
        excluded = ["Legacy controls.txt"]
    elif library_id:
        try:
            index, excluded = store().open(library_id)
        except KeyError as exc:
            raise HTTPException(404, "Library not found.") from exc
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
    else:
        if not files or len(files) > 8:
            raise HTTPException(422, "Select 1–8 documents.")
        chunks = []
        excluded = []
        valid_until = {}
        if len({f.filename for f in files}) != len(files):
            raise HTTPException(422, "Use distinct file names.")
        try:
            expiry = json.loads(dates)
            if not isinstance(expiry, list) or len(expiry) != len(files):
                raise ValueError("Invalid dates.")
            for f, end in zip(files, expiry):
                if not isinstance(end, str):
                    raise TypeError("Invalid expiry.")
                valid_until[f.filename] = end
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
    rows = [index.answer(q) for q in lines]
    if save_as:
        try:
            library_id = store().save(save_as, index, valid_until)
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc
    return {
        "rows": rows,
        "library_id": library_id,
        "excluded": excluded,
        "count": len(index.chunks),
    }
