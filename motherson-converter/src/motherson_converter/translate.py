"""Couche TRADUCTION - la seule qui parle a l'API Claude.

Contrat, volontairement etroit : du texte entre, du texte sort. Cette couche ne
voit jamais un .docx, un .xlsx ni du XML OOXML. Elle recoit des listes de
chaines et un glossaire, elle renvoie des listes de chaines de meme longueur.

Trois garde-fous, dans cet ordre :

1. les segments qui sont des donnees (codes, sigles, references, numeros de
   document) ne partent pas a l'API - ils sont recopies tels quels ;
2. la reponse doit avoir exactement la meme cardinalite que l'entree, sinon on
   retente avec backoff ;
3. si un lot echoue toujours, il est retraduit segment par segment, ce qui
   isole le segment fautif au lieu de perdre les 40 autres.

Le glossaire occupe un bloc systeme marque `cache_control: ephemeral` : il est
identique a chaque appel, donc lu depuis le cache de prompt (0,1x) au lieu
d'etre repaye plein tarif a chaque lot.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

import yaml
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from .cache import TranslationCache
from .pricing import CostEstimate, usage_cost

log = logging.getLogger(__name__)

DEFAULT_MODEL = os.environ.get("MODEL", "claude-haiku-4-5")
DEFAULT_BATCH_SIZE = int(os.environ.get("MOTHERSON_BATCH_SIZE", "40"))
DEFAULT_GLOSSARY = Path(__file__).resolve().parents[2] / "glossary" / "glossary_pl_en_fr.yaml"

# Marge de sortie : la traduction FR est plus longue que l'anglais (~+20 %),
# et le JSON ajoute sa propre ponctuation.
MAX_TOKENS = 8000


class TranslationError(RuntimeError):
    """Reponse inexploitable apres analyse (cardinalite, JSON, champs)."""


# --------------------------------------------------------------------------
# Detection de langue
# --------------------------------------------------------------------------

_PL_CHARS = set("ąćęłńóśźżĄĆĘŁŃÓŚŹŻ")
_PL_WORDS = {
    "i", "w", "z", "na", "do", "nie", "jest", "sie", "się", "dla", "oraz", "że",
    "ze", "po", "przez", "lub", "jako", "który", "ktory", "która", "ktora",
    "materiał", "material", "magazyn", "dokument", "zlecenie", "musi", "należy",
    "nalezy", "wg", "przy", "od", "są", "sa", "być", "byc", "ma", "to",
}
_EN_WORDS = {
    "the", "and", "of", "to", "for", "is", "in", "with", "shall", "must", "be",
    "on", "by", "a", "an", "from", "are", "this", "that", "it", "as", "or",
    "warehouse", "material", "delivery", "order", "document", "system",
}
_FR_WORDS = {
    "le", "la", "les", "des", "du", "de", "et", "un", "une", "dans", "pour",
    "sur", "avec", "est", "sont", "doit", "par", "au", "aux", "ce", "cette",
}

# Beaucoup de titres polonais sont courts et sans diacritiques
# ("Instrukcja magazynowa") : aucun mot-outil pour les trahir. Les suffixes
# flexionnels, eux, restent lisibles.
_PL_SUFFIXES = (
    "acja", "acji", "acje", "owanie", "owania", "ania", "anie", "enia", "enie",
    "ości", "osci", "owa", "owy", "owe", "ego", "ych", "ymi", "ami", "ów", "ow",
    "nych", "nego", "iem", "ach",
)


def detect_lang(text: str) -> str:
    """Devine la langue d'un segment : `pl`, `en`, `fr` ou `unknown`.

    Heuristique volontairement simple : les documents sont soit EN, soit PL,
    soit un empilement PL/EN. Le modele corrige de toute facon les cas limites,
    la detection ne sert qu'a router (faut-il produire un EN en plus du FR ?).
    """
    if not text or not text.strip():
        return "unknown"
    if any(char in _PL_CHARS for char in text):
        return "pl"
    words = {w.strip(".,;:()[]\"'").lower() for w in text.split()}
    pl_score = len(words & _PL_WORDS)
    en_score = len(words & _EN_WORDS)
    fr_score = len(words & _FR_WORDS)
    if not (pl_score or en_score or fr_score):
        pl_score = sum(
            1
            for word in words
            if len(word) >= 6 and word.endswith(_PL_SUFFIXES)
        )
    best = max(pl_score, en_score, fr_score)
    if best == 0:
        return "unknown"
    if pl_score == best:
        return "pl"
    if fr_score == best and fr_score > en_score:
        return "fr"
    return "en"


# --------------------------------------------------------------------------
# Glossaire
# --------------------------------------------------------------------------


@dataclass
class GlossaryTerm:
    fr: str
    en: list[str] = field(default_factory=list)
    pl: list[str] = field(default_factory=list)
    note: str = ""


@dataclass
class Glossary:
    """Le glossaire fige, rendu sous une forme deterministe pour le prompt.

    Le rendu est trie : deux chargements du meme fichier produisent le meme
    bloc systeme, octet pour octet. C'est la condition pour que le cache de
    prompt fasse mouche - un ordre de dictionnaire instable suffirait a le
    faire manquer a chaque appel.
    """

    version: str = "0.0.0"
    terms: list[GlossaryTerm] = field(default_factory=list)
    keep_as_is: list[str] = field(default_factory=list)
    protected_patterns: list[str] = field(default_factory=list)
    path: Path | None = None

    @classmethod
    def load(cls, path: str | Path | None = None) -> "Glossary":
        path = Path(path) if path else DEFAULT_GLOSSARY
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        terms = [
            GlossaryTerm(
                fr=str(entry["fr"]),
                en=[str(x) for x in entry.get("en", [])],
                pl=[str(x) for x in entry.get("pl", [])],
                note=str(entry.get("note", "")),
            )
            for entry in raw.get("terms", [])
        ]
        return cls(
            version=str(raw.get("version", "0.0.0")),
            terms=terms,
            keep_as_is=[str(x) for x in raw.get("keep_as_is", [])],
            protected_patterns=[str(x) for x in raw.get("protected_patterns", [])],
            path=Path(path),
        )

    def __post_init__(self) -> None:
        self._compiled = [re.compile(p) for p in self.protected_patterns]
        self._keep_lower = {k.lower() for k in self.keep_as_is}

    def is_protected(self, text: str) -> bool:
        """Vrai si le segment est une donnee : ne jamais l'envoyer au modele."""
        stripped = text.strip()
        if not stripped:
            return True
        if stripped.lower() in self._keep_lower:
            return True
        if any(pattern.match(stripped) for pattern in self._compiled):
            return True
        # Pas une seule lettre : puces orphelines, numerotation, ponctuation.
        if not any(char.isalpha() for char in stripped):
            return True
        return False

    def prompt_block(self) -> str:
        """Le glossaire tel que le modele le lit. Deterministe et trie."""
        lines = [f"GLOSSAIRE FIGE (version {self.version}) - CONTRAIGNANT.", ""]
        lines.append("Termes source -> traduction francaise IMPOSEE :")
        for term in sorted(self.terms, key=lambda t: t.fr):
            sources = sorted(term.en) + sorted(term.pl)
            if not sources:
                continue
            line = f"  {' | '.join(sources)} -> {term.fr}"
            if term.note:
                line += f"   ({term.note})"
            lines.append(line)
        lines.append("")
        lines.append(
            "Sigles, systemes, transactions et menus a RECOPIER TELS QUELS, "
            "sans traduction ni reformatage :"
        )
        lines.append("  " + ", ".join(sorted(self.keep_as_is)))
        return "\n".join(lines)


# --------------------------------------------------------------------------
# Prompt systeme
# --------------------------------------------------------------------------

SYSTEM_RULES = """\
Tu es traducteur technique pour une usine du groupe Motherson \
(Kabel-Technik-Polska). Tu traduis de la documentation logistique et qualite \
industrielle : instructions de travail, procedures, formulaires qualite.

Les livrables servent a la FORMATION D'OPERATEURS et aux AUDITS (IATF, audits \
client). Une traduction fausse ou approximative a des consequences reelles. La \
fidelite et la coherence terminologique priment sur l'elegance.

REGLES ABSOLUES

1. Traduis vers un francais METIER fluide, celui d'un responsable logistique \
francophone. Jamais de mot-a-mot, jamais de calque de la syntaxe source.
2. Respecte le glossaire ci-dessous SANS EXCEPTION. Si un terme y figure, sa \
traduction francaise est imposee, meme si une autre te semble meilleure.
3. NE TRADUIS PAS et ne reformate pas : les sigles systeme, les noms de \
transactions et de menus (proALPHA, EDI, ZLO, "Function -> ..."), les numeros \
de document (RS_GM_IM_..., DP_..., SQ_...), les references d'article, les MPN, \
les codes. Recopie-les a l'identique, y compris la casse et la ponctuation.
4. Garde intactes toutes les donnees : nombres, dates, unites, references, noms \
propres, noms de societes, noms de fichiers.
5. N'invente rien, ne resume rien, n'omets rien. Un segment vide de sens \
(numerotation seule, ponctuation) est recopie tel quel.
6. Conserve la ponctuation de fin, les majuscules initiales, et les marqueurs \
de mise en forme presents dans le segment (deux-points final, parentheses).
7. Si le segment est deja dans la langue cible, recopie-le sans le reecrire.
8. Chaque segment est traduit INDEPENDAMMENT : ne fusionne jamais deux \
segments, n'en deplace pas le contenu de l'un vers l'autre.

FORMAT DE SORTIE - CONTRAT STRICT

Reponds UNIQUEMENT par un objet JSON valide, sans texte avant ni apres, sans \
bloc de code markdown :

{"translations": [{"i": 0, "t": "..."}, {"i": 1, "t": "..."}]}

Le tableau doit contenir EXACTEMENT un objet par segment recu, avec le meme \
index "i" que l'entree, dans l'ordre. Aucun segment ne doit etre fusionne, \
omis ou ajoute."""

SUGGEST_SYSTEM = """\
Tu analyses de la documentation logistique et qualite industrielle (Motherson / \
Kabel-Technik-Polska) pour enrichir un glossaire de traduction PL/EN -> FR.

On te donne un glossaire existant et des segments source. Repere les termes \
METIER RECURRENTS qui ne figurent pas encore au glossaire et dont la traduction \
doit etre figee pour rester coherente sur une centaine de documents.

Ignore : les mots courants, les termes qui n'apparaissent qu'une fois, les \
sigles deja listes, les codes et references.

Reponds UNIQUEMENT par un objet JSON valide, sans texte autour :

{"suggestions": [{"source": "...", "lang": "en|pl", "fr": "...", \
"occurrences": 3, "rationale": "..."}]}"""


# --------------------------------------------------------------------------
# Moteur de traduction
# --------------------------------------------------------------------------


@dataclass
class TranslationStats:
    api_calls: int = 0
    segments_total: int = 0
    segments_from_cache: int = 0
    segments_protected: int = 0
    segments_translated: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    cost_usd: float = 0.0
    retries: int = 0
    single_segment_fallbacks: int = 0

    def as_dict(self) -> dict:
        data = dict(self.__dict__)
        data["cost_usd"] = round(self.cost_usd, 6)
        return data


class TranslationEngine:
    """Traduit des listes de chaines, avec cache disque et lots.

    `client` est injectable : les tests passent un double, le CLI passe un
    client `anthropic.Anthropic()`. Aucun appel reseau n'a lieu a la
    construction.
    """

    def __init__(
        self,
        glossary: Glossary | None = None,
        cache: TranslationCache | None = None,
        client: Any = None,
        model: str | None = None,
        batch_size: int | None = None,
        max_retries: int = 3,
    ) -> None:
        self.glossary = glossary or Glossary.load()
        self.cache = cache if cache is not None else TranslationCache(
            os.environ.get("MOTHERSON_CACHE_PATH", ".cache/translations.sqlite")
        )
        self.model = model or DEFAULT_MODEL
        self.batch_size = batch_size or DEFAULT_BATCH_SIZE
        self.max_retries = max_retries
        self.stats = TranslationStats()
        self._client = client
        self._system_blocks = self._build_system_blocks()

    # -- client ------------------------------------------------------------

    @property
    def client(self) -> Any:
        """Client Anthropic, cree a la premiere utilisation reelle."""
        if self._client is None:
            import anthropic  # import tardif : `estimate` sans cle doit marcher

            self._client = anthropic.Anthropic()
        return self._client

    def _build_system_blocks(self) -> list[dict]:
        """Bloc systeme unique et stable -> cache de prompt a 0,1x.

        La langue cible n'est PAS ici : elle voyage dans le message utilisateur.
        Sinon traduire vers FR puis vers EN creerait deux prefixes distincts et
        diviserait le taux de cache par deux.
        """
        return [
            {
                "type": "text",
                "text": SYSTEM_RULES + "\n\n" + self.glossary.prompt_block(),
                "cache_control": {"type": "ephemeral"},
            }
        ]

    # -- API publique ------------------------------------------------------

    def translate_texts(
        self,
        texts: Sequence[str],
        target_lang: str = "fr",
        use_batch_api: bool = False,
    ) -> list[str]:
        """Traduit une liste de chaines. Renvoie une liste de MEME longueur.

        L'ordre et la cardinalite sont garantis quoi qu'il arrive : les
        segments proteges et les succes de cache sont replaces a leur index
        d'origine, et un segment que le modele echoue a traduire est renvoye
        inchange plutot que perdu.
        """
        self.stats.segments_total += len(texts)
        results: list[str | None] = [None] * len(texts)
        to_translate: dict[str, list[int]] = {}

        for index, text in enumerate(texts):
            if self.glossary.is_protected(text):
                results[index] = text
                self.stats.segments_protected += 1
                continue
            if detect_lang(text) == target_lang:
                # Deja dans la langue cible : on garde tel quel (regle 7).
                results[index] = text
                self.stats.segments_protected += 1
                continue
            hit = self.cache.get(text, target_lang, self.glossary.version)
            if hit is not None:
                results[index] = hit
                self.stats.segments_from_cache += 1
                continue
            to_translate.setdefault(text, []).append(index)

        unique_texts = list(to_translate.keys())
        if unique_texts:
            if use_batch_api:
                translations = self._translate_via_batch_api(unique_texts, target_lang)
            else:
                translations = self._translate_sync(unique_texts, target_lang)
            for source, translation in zip(unique_texts, translations):
                self.cache.set(
                    source, target_lang, self.glossary.version, translation, self.model
                )
                for index in to_translate[source]:
                    results[index] = translation
            self.stats.segments_translated += len(unique_texts)

        return [text if value is None else value for text, value in zip(texts, results)]

    def translate_bilingual(
        self, texts: Sequence[str], use_batch_api: bool = False
    ) -> list[tuple[str, str]]:
        """Renvoie (FR, EN) pour chaque segment, quelle que soit sa langue source.

        Un segment deja anglais garde son anglais d'origine comme version EN
        (regle du prompt : on ne reecrit pas la langue deja produite par le
        redacteur). Un segment polonais est traduit vers les deux langues.
        """
        fr = self.translate_texts(texts, "fr", use_batch_api=use_batch_api)
        needs_en = [
            index for index, text in enumerate(texts) if detect_lang(text) not in ("en",)
        ]
        en: list[str] = list(texts)
        if needs_en:
            subset = [texts[i] for i in needs_en]
            translated = self.translate_texts(subset, "en", use_batch_api=use_batch_api)
            for index, value in zip(needs_en, translated):
                en[index] = value
        return list(zip(fr, en))

    # -- mode synchrone ----------------------------------------------------

    def _translate_sync(self, texts: list[str], target_lang: str) -> list[str]:
        out: list[str] = []
        for start in range(0, len(texts), self.batch_size):
            chunk = texts[start : start + self.batch_size]
            out.extend(self._translate_chunk(chunk, target_lang))
        return out

    def _translate_chunk(self, chunk: list[str], target_lang: str) -> list[str]:
        """Un lot -> une requete. Repli segment par segment en dernier recours."""
        try:
            return self._call_with_retry(chunk, target_lang)
        except Exception as exc:  # noqa: BLE001 - on degrade, on n'echoue pas
            log.warning(
                "Lot de %d segments en echec (%s) - repli segment par segment",
                len(chunk),
                exc,
            )
            self.stats.single_segment_fallbacks += 1
            out: list[str] = []
            for text in chunk:
                try:
                    out.append(self._call_with_retry([text], target_lang)[0])
                except Exception as inner:  # noqa: BLE001
                    log.error("Segment intraduisible, conserve tel quel : %r (%s)", text, inner)
                    out.append(text)
            return out

    def _call_with_retry(self, chunk: list[str], target_lang: str) -> list[str]:
        attempt = {"n": 0}

        @retry(
            retry=retry_if_exception_type((TranslationError, Exception)),
            stop=stop_after_attempt(self.max_retries),
            wait=wait_exponential(multiplier=1, min=2, max=30),
            reraise=True,
        )
        def _run() -> list[str]:
            if attempt["n"]:
                self.stats.retries += 1
            attempt["n"] += 1
            response = self._request(chunk, target_lang)
            return self._parse_translations(self._response_text(response), len(chunk))

        return _run()

    def _request(self, chunk: list[str], target_lang: str) -> Any:
        message = self.client.messages.create(
            model=self.model,
            max_tokens=MAX_TOKENS,
            system=self._system_blocks,
            messages=[{"role": "user", "content": self._user_prompt(chunk, target_lang)}],
        )
        self.stats.api_calls += 1
        self._record_usage(message)
        return message

    def _record_usage(self, message: Any) -> None:
        usage = getattr(message, "usage", None)
        if usage is None:
            return
        self.stats.input_tokens += getattr(usage, "input_tokens", 0) or 0
        self.stats.output_tokens += getattr(usage, "output_tokens", 0) or 0
        self.stats.cache_read_tokens += getattr(usage, "cache_read_input_tokens", 0) or 0
        self.stats.cache_write_tokens += getattr(usage, "cache_creation_input_tokens", 0) or 0
        cost = usage_cost(self.model, usage)
        if cost:
            self.stats.cost_usd += cost

    # -- prompt et analyse de la reponse -----------------------------------

    @staticmethod
    def _target_label(target_lang: str) -> str:
        return {"fr": "FRANCAIS", "en": "ANGLAIS"}.get(target_lang, target_lang.upper())

    def _user_prompt(self, chunk: Sequence[str], target_lang: str) -> str:
        payload = [{"i": index, "t": text} for index, text in enumerate(chunk)]
        return (
            f"Langue cible : {self._target_label(target_lang)}.\n"
            f"Traduis les {len(chunk)} segments suivants. "
            f"Renvoie exactement {len(chunk)} traductions.\n\n"
            + json.dumps(payload, ensure_ascii=False)
        )

    @staticmethod
    def _response_text(message: Any) -> str:
        blocks = getattr(message, "content", None) or []
        parts = []
        for block in blocks:
            if getattr(block, "type", None) == "text":
                parts.append(block.text)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(block["text"])
        return "\n".join(parts).strip()

    @staticmethod
    def _extract_json(text: str) -> str:
        """Isole l'objet JSON, meme si le modele l'a enrobe de prose ou de ```."""
        fenced = re.search(r"```(?:json)?\s*(.+?)```", text, re.DOTALL)
        if fenced:
            text = fenced.group(1).strip()
        start = text.find("{")
        if start == -1:
            raise TranslationError("aucun objet JSON dans la reponse")
        depth = 0
        in_string = False
        escaped = False
        for index in range(start, len(text)):
            char = text[index]
            if in_string:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == '"':
                    in_string = False
                continue
            if char == '"':
                in_string = True
            elif char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    return text[start : index + 1]
        raise TranslationError("objet JSON tronque dans la reponse")

    def _parse_translations(self, text: str, expected: int) -> list[str]:
        """Convertit la reponse en liste alignee. Cardinalite obligatoire."""
        try:
            payload = json.loads(self._extract_json(text))
        except json.JSONDecodeError as exc:
            raise TranslationError(f"JSON invalide : {exc}") from exc

        items = payload.get("translations")
        if not isinstance(items, list):
            raise TranslationError("champ 'translations' absent ou mal forme")
        if len(items) != expected:
            raise TranslationError(
                f"cardinalite : {len(items)} traductions pour {expected} segments"
            )

        out: list[str | None] = [None] * expected
        for position, item in enumerate(items):
            if not isinstance(item, dict) or "t" not in item:
                raise TranslationError(f"entree {position} mal formee : {item!r}")
            index = item.get("i", position)
            if not isinstance(index, int) or not 0 <= index < expected:
                index = position
            if out[index] is not None:
                raise TranslationError(f"index {index} renvoye deux fois")
            out[index] = str(item["t"])
        if any(value is None for value in out):
            raise TranslationError("index manquant dans la reponse")
        return [str(value) for value in out]

    # -- Batch API ---------------------------------------------------------

    def _translate_via_batch_api(
        self, texts: list[str], target_lang: str, poll_seconds: int = 30
    ) -> list[str]:
        """Traduit via la Batch API : -50 % sur le cout, traitement asynchrone.

        A reserver aux gros volumes : la latence se compte en minutes (jusqu'a
        24 h au pire), contre quelques secondes en synchrone.
        """
        from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
        from anthropic.types.messages.batch_create_params import Request

        chunks = [
            texts[start : start + self.batch_size]
            for start in range(0, len(texts), self.batch_size)
        ]
        requests = [
            Request(
                custom_id=f"chunk-{position}",
                params=MessageCreateParamsNonStreaming(
                    model=self.model,
                    max_tokens=MAX_TOKENS,
                    system=self._system_blocks,
                    messages=[
                        {"role": "user", "content": self._user_prompt(chunk, target_lang)}
                    ],
                ),
            )
            for position, chunk in enumerate(chunks)
        ]

        batch = self.client.messages.batches.create(requests=requests)
        log.info("Batch API : %s soumis (%d requetes)", batch.id, len(requests))
        while True:
            batch = self.client.messages.batches.retrieve(batch.id)
            if batch.processing_status == "ended":
                break
            log.info("Batch %s : %s", batch.id, batch.processing_status)
            time.sleep(poll_seconds)

        # Les resultats arrivent dans un ordre quelconque : on indexe par
        # custom_id, jamais par position.
        by_chunk: dict[int, list[str]] = {}
        failed: list[int] = []
        for result in self.client.messages.batches.results(batch.id):
            position = int(str(result.custom_id).split("-")[-1])
            if result.result.type != "succeeded":
                failed.append(position)
                continue
            self.stats.api_calls += 1
            message = result.result.message
            self._record_usage(message)
            try:
                by_chunk[position] = self._parse_translations(
                    self._response_text(message), len(chunks[position])
                )
            except TranslationError as exc:
                log.warning("Lot %d illisible (%s) - repli synchrone", position, exc)
                failed.append(position)

        for position in failed:
            by_chunk[position] = self._translate_chunk(chunks[position], target_lang)

        out: list[str] = []
        for position in range(len(chunks)):
            out.extend(by_chunk[position])
        return out

    # -- estimation et suggestions ----------------------------------------

    def estimate(
        self, texts: Sequence[str], target_lang: str = "fr", batch: bool = False
    ) -> CostEstimate:
        """Compte les tokens reels via l'API et chiffre le lot AVANT de payer.

        Les segments proteges et les succes de cache sont exclus du compte :
        l'estimation porte sur ce qui partira reellement a l'API.
        """
        pending = [
            text
            for text in dict.fromkeys(texts)
            if not self.glossary.is_protected(text)
            and detect_lang(text) != target_lang
            and self.cache.get(text, target_lang, self.glossary.version) is None
        ]
        if not pending:
            return CostEstimate(self.model, 0, 0, batch=batch)

        chunks = [
            pending[start : start + self.batch_size]
            for start in range(0, len(pending), self.batch_size)
        ]
        total_input = 0
        system_tokens = 0
        for position, chunk in enumerate(chunks):
            counted = self.client.messages.count_tokens(
                model=self.model,
                system=self._system_blocks,
                messages=[{"role": "user", "content": self._user_prompt(chunk, target_lang)}],
            )
            total_input += counted.input_tokens
            if position == 0:
                system_tokens = self.client.messages.count_tokens(
                    model=self.model,
                    system=self._system_blocks,
                    messages=[{"role": "user", "content": "x"}],
                ).input_tokens

        # Le bloc systeme est ecrit une fois puis relu depuis le cache.
        cached_input = system_tokens * max(len(chunks) - 1, 0)
        # La sortie est du JSON : le texte traduit (~1,2x l'entree utile) plus
        # l'enrobage. On majore volontairement pour ne pas sous-estimer.
        payload_tokens = max(total_input - system_tokens * len(chunks), 0)
        output_tokens = int(payload_tokens * 1.4) + 40 * len(chunks)

        return CostEstimate(
            model=self.model,
            input_tokens=total_input,
            output_tokens=output_tokens,
            cached_input_tokens=cached_input,
            batch=batch,
        )

    def suggest_glossary_terms(
        self, texts: Sequence[str], max_segments: int = 400
    ) -> list[dict]:
        """Propose des termes recurrents absents du glossaire.

        Rien n'est ajoute automatiquement : la sortie est une proposition que
        l'utilisateur recopie manuellement dans le YAML apres validation. Sur
        des documents d'audit, un glossaire qui s'enrichit tout seul est une
        derive terminologique qui ne se voit qu'a la relecture finale.
        """
        sample = [t for t in dict.fromkeys(texts) if not self.glossary.is_protected(t)]
        sample = sample[:max_segments]
        if not sample:
            return []
        message = self.client.messages.create(
            model=self.model,
            max_tokens=4000,
            system=[
                {
                    "type": "text",
                    "text": SUGGEST_SYSTEM + "\n\n" + self.glossary.prompt_block(),
                    "cache_control": {"type": "ephemeral"},
                }
            ],
            messages=[
                {
                    "role": "user",
                    "content": "Segments a analyser :\n"
                    + json.dumps(sample, ensure_ascii=False),
                }
            ],
        )
        self.stats.api_calls += 1
        self._record_usage(message)
        try:
            payload = json.loads(self._extract_json(self._response_text(message)))
        except (TranslationError, json.JSONDecodeError) as exc:
            log.warning("Suggestions illisibles : %s", exc)
            return []
        suggestions = payload.get("suggestions", [])
        known = {t.lower() for term in self.glossary.terms for t in term.en + term.pl}
        return [
            item
            for item in suggestions
            if isinstance(item, dict) and str(item.get("source", "")).lower() not in known
        ]


def collect_texts(segments: Iterable[Any]) -> list[str]:
    """Extrait les chaines d'un iterable de `Segment` ou de str."""
    out: list[str] = []
    for item in segments:
        out.append(item if isinstance(item, str) else item.text)
    return out
