"""Cache disque des traductions : hash(texte, langue cible, glossaire) -> traduction.

Sans ce cache, un lot de 100 fichiers interrompu a mi-parcours se repaie
integralement au redemarrage. Avec, la reprise est gratuite : seuls les
segments jamais vus partent a l'API.

Le modele ne fait PAS partie de la cle : une traduction validee reste valide si
on change de modele. Le glossaire, lui, en fait partie - le faire evoluer doit
invalider les traductions qui ne le respectaient pas encore.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path

_SCHEMA = """
CREATE TABLE IF NOT EXISTS translations (
    key            TEXT PRIMARY KEY,
    source_text    TEXT NOT NULL,
    target_lang    TEXT NOT NULL,
    glossary_ver   TEXT NOT NULL,
    translation    TEXT NOT NULL,
    model          TEXT,
    created_at     REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_translations_lang ON translations(target_lang);
"""


def cache_key(text: str, target_lang: str, glossary_version: str) -> str:
    """Cle stable d'un segment. Le texte est pris tel quel, espaces compris."""
    digest = hashlib.sha256()
    digest.update(text.encode("utf-8"))
    digest.update(b"\x00")
    digest.update(target_lang.encode("utf-8"))
    digest.update(b"\x00")
    digest.update(glossary_version.encode("utf-8"))
    return digest.hexdigest()


@dataclass
class CacheStats:
    hits: int = 0
    misses: int = 0
    writes: int = 0

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total else 0.0

    def as_dict(self) -> dict:
        return {
            "hits": self.hits,
            "misses": self.misses,
            "writes": self.writes,
            "hit_rate": round(self.hit_rate, 4),
        }


class TranslationCache:
    """Cache SQLite, sur disque, sur du texte uniquement.

    Utilisable en `with`, ou directement (la connexion est ouverte a la
    demande). `path=":memory:"` donne un cache jetable pour les tests.
    """

    def __init__(self, path: str | Path = ".cache/translations.sqlite") -> None:
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._conn.executescript(_SCHEMA)
        self._conn.commit()
        self.stats = CacheStats()

    def __enter__(self) -> "TranslationCache":
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def get(self, text: str, target_lang: str, glossary_version: str) -> str | None:
        key = cache_key(text, target_lang, glossary_version)
        with self._lock:
            row = self._conn.execute(
                "SELECT translation FROM translations WHERE key = ?", (key,)
            ).fetchone()
        if row is None:
            self.stats.misses += 1
            return None
        self.stats.hits += 1
        return row[0]

    def set(
        self,
        text: str,
        target_lang: str,
        glossary_version: str,
        translation: str,
        model: str | None = None,
    ) -> None:
        key = cache_key(text, target_lang, glossary_version)
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO translations "
                "(key, source_text, target_lang, glossary_ver, translation, model, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (key, text, target_lang, glossary_version, translation, model, time.time()),
            )
            self._conn.commit()
        self.stats.writes += 1

    def get_many(
        self, texts: list[str], target_lang: str, glossary_version: str
    ) -> dict[str, str]:
        """Renvoie {texte source: traduction} pour les textes deja connus."""
        found: dict[str, str] = {}
        for text in texts:
            hit = self.get(text, target_lang, glossary_version)
            if hit is not None:
                found[text] = hit
        return found

    def set_many(
        self,
        pairs: dict[str, str],
        target_lang: str,
        glossary_version: str,
        model: str | None = None,
    ) -> None:
        for source, translation in pairs.items():
            self.set(source, target_lang, glossary_version, translation, model)

    def count(self) -> int:
        with self._lock:
            return self._conn.execute("SELECT COUNT(*) FROM translations").fetchone()[0]

    def export_json(self, path: str | Path) -> None:
        """Export lisible du cache, pour la relecture humaine du vocabulaire."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT source_text, target_lang, translation FROM translations "
                "ORDER BY target_lang, source_text"
            ).fetchall()
        payload = [
            {"source": row[0], "target_lang": row[1], "translation": row[2]} for row in rows
        ]
        Path(path).write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
