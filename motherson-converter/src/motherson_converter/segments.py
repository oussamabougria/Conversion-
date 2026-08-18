"""Structures de donnees partagees entre le moteur et la couche traduction.

Ces objets sont la seule chose qui circule entre les parsers, la traduction et
les renderers. Ils ne contiennent que du texte et des metadonnees : aucun objet
python-docx / openpyxl / python-pptx ne traverse cette frontiere.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

# Nature d'un bloc de texte, utilisee par les renderers pour choisir la mise en
# forme (puce, note en rouge, titre gras...).
BlockKind = Literal[
    "title",  # titre de section (niveau 2) -> titre de slide
    "subtitle",  # sous-titre (niveau 3) -> gras dans la slide
    "paragraph",
    "bullet",
    "subbullet",
    "note",  # NOTE / UWAGA / REMARQUE
    "caption",  # legende d'image
    "term",  # entree de terminologie
    "table_cell",
    "cell",  # cellule Excel
]

Lang = Literal["pl", "en", "fr", "unknown"]


@dataclass
class Segment:
    """Une chaine a traduire, avec juste ce qu'il faut pour la remettre en place.

    `key` est l'adresse de retour cote moteur (index de bloc, coordonnee de
    cellule...). La couche traduction ne l'interprete jamais.
    """

    text: str
    kind: BlockKind = "paragraph"
    key: str = ""
    lang: Lang = "unknown"
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class Bilingual:
    """Un bloc rendu, dans les deux langues du livrable.

    `primary` est la langue mise en avant (noir, en premier), `secondary` la
    langue de reference (italique gris). L'ordre FR/EN ou EN/FR est decide par
    le renderer selon `--target`.
    """

    fr: str = ""
    en: str = ""
    kind: BlockKind = "paragraph"
    meta: dict[str, Any] = field(default_factory=dict)

    def pair(self, target: str) -> tuple[str, str]:
        """Renvoie (principal, secondaire) selon la cible `fr-en` ou `en-fr`."""
        if target == "en-fr":
            return self.en, self.fr
        return self.fr, self.en


@dataclass
class ImageRef:
    """Une image de contenu extraite du .docx (le logo des en-tetes est exclu)."""

    path: Path
    width_px: int = 0
    height_px: int = 0
    caption: Bilingual | None = None
    order: int = 0


@dataclass
class Block:
    """Un bloc de contenu d'une section : texte bilingue ou tableau."""

    kind: BlockKind = "paragraph"
    source: str = ""
    translated: Bilingual | None = None
    table: list[list[str]] | None = None
    table_translated: list[list[Bilingual]] | None = None
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class Section:
    """Une section numerotee du document source.

    `number` est le prefixe corrige ("7.2"), `level` sa profondeur (2 pour
    "7.2"). Une section de niveau 2 devient une slide ; une section de niveau 3
    devient un sous-titre gras dans la slide parente.
    """

    number: str
    title: str
    level: int
    blocks: list[Block] = field(default_factory=list)
    images: list[ImageRef] = field(default_factory=list)
    children: list["Section"] = field(default_factory=list)
    original_number: str = ""
    title_translated: Bilingual | None = None


@dataclass
class DocumentModel:
    """Le document source, une fois parse : ce que voit le renderer PPTX."""

    source_path: Path
    doc_number: str = ""
    revision: str = ""
    title: str = ""
    title_translated: Bilingual | None = None
    introduction: list[Block] = field(default_factory=list)
    scope: list[Block] = field(default_factory=list)
    responsibilities: list[Block] = field(default_factory=list)
    terminology: list[Block] = field(default_factory=list)
    related_documents: list[Block] = field(default_factory=list)
    content_sections: list[Section] = field(default_factory=list)
    renumbering_log: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def iter_blocks(self):
        """Tous les blocs du document, dans l'ordre, y compris les sections."""
        for group in (
            self.introduction,
            self.scope,
            self.responsibilities,
            self.terminology,
            self.related_documents,
        ):
            yield from group
        for section in self.content_sections:
            yield from section.blocks
            for child in section.children:
                yield from child.blocks
