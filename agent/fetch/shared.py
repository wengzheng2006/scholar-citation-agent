"""Bounded, cross-run response cache. Run-local evidence is never evicted here."""
import gzip
import hashlib
import io
import json
import os
import sqlite3
import time
import zlib
from contextlib import closing
from pathlib import Path
from urllib.parse import urlsplit

from .client import FetchResponse


class SharedCache:
    def __init__(self, directory, limit=256 * 1024**2):
        self.path = Path(directory) / "public.sqlite3"
        self.limit = limit
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("""CREATE TABLE IF NOT EXISTS objects (
                key TEXT PRIMARY KEY, expires REAL, used REAL, url TEXT,
                headers TEXT, digest TEXT, body BLOB)""")
            db.execute("CREATE INDEX IF NOT EXISTS recent ON objects(used)")

            db.execute("""CREATE TABLE IF NOT EXISTS paper_sources (
                paper TEXT PRIMARY KEY, object_key TEXT, source TEXT, digest TEXT)""")
            db.execute("CREATE INDEX IF NOT EXISTS source_objects ON paper_sources(object_key)")
            db.execute("""CREATE TRIGGER IF NOT EXISTS forget_source AFTER DELETE ON objects
                BEGIN DELETE FROM paper_sources WHERE object_key=OLD.key; END""")

    def remember(self, paper, key, source, digest):
        # Store a pointer only. Never persist a second body, a signed URL or API credentials.
        try:
            with closing(sqlite3.connect(self.path)) as db, db:
                db.execute("""INSERT OR REPLACE INTO paper_sources
                    SELECT ?,key,?,digest FROM objects WHERE key=? AND digest=? AND expires>?""",
                           (paper, source, key, digest, time.time()))
        except sqlite3.Error:
            pass

    def preferred(self, paper):
        try:
            with closing(sqlite3.connect(self.path)) as db:
                row = db.execute("""SELECT source,object_key,digest FROM paper_sources
                    WHERE paper=?""", (paper,)).fetchone()
            if row:
                response = self.get(row[1])
                if response and hashlib.sha256(response.body).hexdigest() == row[2]:
                    return row[0], response
        except sqlite3.Error:
            pass
        return None

    def get(self, key):
        try:
            with closing(sqlite3.connect(self.path)) as db, db:
                row = db.execute("SELECT url,headers,digest,body FROM objects WHERE key=? AND expires>?",
                                 (key, time.time())).fetchone()
                if row is None:
                    return None
                with gzip.GzipFile(fileobj=io.BytesIO(row[3])) as stream:
                    body = stream.read(24 * 1024**2 + 1)
                if len(body) > 24 * 1024**2:
                    return None
                if hashlib.sha256(body).hexdigest() != row[2]:
                    return None
                db.execute("UPDATE objects SET used=? WHERE key=?", (time.time(), key))
                return FetchResponse(200, row[0], json.loads(row[1]), body, from_cache=True)
        except (sqlite3.Error, OSError, ValueError, EOFError, zlib.error):
            return None

    def put(self, key, url, response):
        body = response.body
        host = urlsplit(url).hostname
        if not body or len(body) > 24 * 1024**2:
            return
        days = 30
        if host in ("api.openalex.org", "api.semanticscholar.org"):
            try:
                data = json.loads(body)
            except ValueError:
                return
            if not isinstance(data, dict) or "error" in data:
                return
            days = 3
        elif ((host == "content.openalex.org" and url.endswith(".grobid-xml"))
              or (host == "arxiv.org" and "/html/" in url)):
            try:
                prefix = body
                if body.startswith(b"\x1f\x8b"):
                    with gzip.GzipFile(fileobj=io.BytesIO(body)) as stream:
                        prefix = stream.read(12 * 1024**2 + 1)
            except (OSError, EOFError, zlib.error):
                return
            if len(prefix) > 12 * 1024**2:
                return
            if host == "arxiv.org" and b"ltx_document" not in prefix:
                return
            if host == "content.openalex.org" and b"<TEI" not in prefix[:2048]:
                return
        elif not body.lstrip().startswith(b"%PDF-"):
            return
        compressed = gzip.compress(body, compresslevel=2)
        if len(compressed) > self.limit:
            return
        now = time.time()
        try:
            with closing(sqlite3.connect(self.path)) as db, db:
                db.execute("DELETE FROM objects WHERE expires<=? OR key=?", (now, key))
                used = db.execute("SELECT coalesce(sum(length(body)),0) FROM objects").fetchone()[0]
                while used + len(compressed) > self.limit:
                    oldest, size = db.execute("SELECT key,length(body) FROM objects ORDER BY used LIMIT 1").fetchone()
                    db.execute("DELETE FROM objects WHERE key=?", (oldest,))
                    used -= size
                db.execute("INSERT INTO objects VALUES (?,?,?,?,?,?,?)",
                           (key, now + days * 86400, now, response.url, json.dumps(response.headers),
                            hashlib.sha256(body).hexdigest(), compressed))
        except sqlite3.Error:
            pass


def shared_cache():
    directory = os.environ.get("SCHOLAR_CACHE_DIR", Path(__file__).resolve().parents[2] / ".scholar-cache")
    if not directory:
        return None
    try:
        return SharedCache(directory, int(os.environ.get("SCHOLAR_CACHE_MIB", "256")) * 1024**2)
    except (OSError, sqlite3.Error, ValueError):
        return None
