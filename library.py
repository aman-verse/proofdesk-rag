"""Single-worker, immutable evidence snapshots. SQL owns visibility."""

import os
from dataclasses import asdict
from datetime import date
from pathlib import Path
from threading import RLock
from uuid import uuid4

import numpy as np
from qdrant_client import QdrantClient, models
from sqlalchemy import JSON, Column, MetaData, String, Table, create_engine, select
from sqlalchemy.exc import IntegrityError

from rag import Chunk, Index

metadata = MetaData()
libraries = Table(
    "proofdesk_libraries_v1",
    metadata,
    Column("id", String(32), primary_key=True),
    Column("name", String(80), nullable=False, unique=True),
    Column("passages", JSON, nullable=False),
    Column("expiry", JSON, nullable=False),
)


def collection(key):
    return "proofdesk_minilm_v1_" + key


class LibraryStore:
    def __init__(self, folder: Path, database=None, endpoint=None):
        folder.mkdir(parents=True, exist_ok=True)
        database = database or f"sqlite:///{(folder / 'catalog.sqlite').as_posix()}"
        database = database.replace("postgresql://", "postgresql+psycopg://", 1)
        self.db = create_engine(database, pool_pre_ping=True)
        metadata.create_all(self.db)
        self.lock = RLock()
        self.client = (
            QdrantClient(url=endpoint, api_key=os.getenv("QDRANT_API_KEY"))
            if endpoint
            else QdrantClient(path=str(folder / "vectors"))
        )
        self.backend = (
            self.db.dialect.name + " / Qdrant " + ("server" if endpoint else "embedded")
        )

    def close(self):
        self.client.close()
        self.db.dispose()

    def list(self):
        with self.db.connect() as conn:
            return [
                dict(row)
                for row in conn.execute(
                    select(libraries.c.id, libraries.c.name).order_by(libraries.c.name)
                ).mappings()
            ]

    def save(self, name, index, expiry):
        name = name.strip()
        if not 1 <= len(name) <= 80:
            raise ValueError("Choose a library name up to 80 characters.")
        key = uuid4().hex
        with self.lock:
            try:
                with self.db.begin() as conn:
                    conn.execute(
                        libraries.insert().values(
                            id=key,
                            name=name,
                            passages=[asdict(c) for c in index.chunks],
                            expiry=expiry,
                        )
                    )
                    self.client.create_collection(
                        collection(key),
                        vectors_config=models.VectorParams(
                            size=384, distance=models.Distance.COSINE
                        ),
                    )
                    self.client.upsert(
                        collection(key),
                        points=[
                            models.PointStruct(id=i, vector=v.tolist())
                            for i, v in enumerate(index.vectors)
                        ],
                        wait=True,
                    )
            except IntegrityError as exc:
                raise ValueError(
                    "That library name already exists. Choose another name."
                ) from exc
            except Exception:
                # Never remove another snapshot on a failed write.
                if self.client.collection_exists(collection(key)):
                    self.client.delete_collection(collection(key))
                raise
        return key

    def open(self, key):
        with self.db.connect() as conn:
            row = (
                conn.execute(select(libraries).where(libraries.c.id == key))
                .mappings()
                .one_or_none()
            )
        if not row:
            raise KeyError(key)
        expired = [
            name
            for name, end in row["expiry"].items()
            if end and date.fromisoformat(end) < date.today()
        ]
        active = {
            i: Chunk(**c)
            for i, c in enumerate(row["passages"])
            if c["source"] not in expired
        }
        if not active:
            raise ValueError("All documents in this library have expired.")

        def search(vector):
            # Request every active score to retain the same hybrid scoring as NumPy.
            with self.lock:
                result = self.client.query_points(
                    collection(key),
                    query=vector.tolist(),
                    query_filter=models.Filter(
                        must=[models.HasIdCondition(has_id=list(active))]
                    ),
                    limit=len(active),
                    with_payload=False,
                    with_vectors=False,
                )
            scores = {p.id: p.score for p in result.points}
            if scores.keys() != active.keys():
                raise RuntimeError("Incomplete Qdrant collection")
            return np.array([scores[i] for i in active])

        return Index(list(active.values()), dense_search=search), expired

    def delete(self, key):
        with self.lock, self.db.begin() as conn:
            result = conn.execute(libraries.delete().where(libraries.c.id == key))
            if not result.rowcount:
                raise KeyError(key)
            if self.client.collection_exists(collection(key)):
                self.client.delete_collection(collection(key))
