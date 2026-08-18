"""Tests de la couche traduction : cardinalite, cache, retry, garde-fous."""

from __future__ import annotations

import json

import pytest

from conftest import FakeClient, echo_responder, segments_of
from motherson_converter.cache import TranslationCache
from motherson_converter.translate import (
    Glossary,
    TranslationEngine,
    TranslationError,
    detect_lang,
)


@pytest.fixture
def glossary() -> Glossary:
    return Glossary.load()


@pytest.fixture
def cache() -> TranslationCache:
    return TranslationCache(":memory:")


def make_engine(responder, glossary, cache, **kwargs) -> TranslationEngine:
    return TranslationEngine(
        glossary=glossary,
        cache=cache,
        client=FakeClient(responder),
        model="claude-haiku-4-5",
        **kwargs,
    )


# -- glossaire -------------------------------------------------------------


def test_glossary_loads_and_is_versioned(glossary):
    assert glossary.version
    assert len(glossary.terms) > 20
    assert "proALPHA" in glossary.keep_as_is


def test_glossary_prompt_block_is_deterministic(glossary):
    other = Glossary.load()
    assert glossary.prompt_block() == other.prompt_block()


def test_glossary_prompt_block_carries_imposed_terms(glossary):
    block = glossary.prompt_block()
    assert "magasin" in block
    assert "carte des manques" in block
    assert "jamais \"entrepot\"" in block


@pytest.mark.parametrize(
    "text",
    [
        "RS_GM_IM_000003",
        "proALPHA",
        "ZLO",
        "12,5",
        "Rev. 3",
        "Function -> Warehouse -> Picking",
        "   ",
        "1.",
        "MPN-4451-AB",
    ],
)
def test_protected_segments_never_reach_the_api(text, glossary, cache):
    engine = make_engine(echo_responder(), glossary, cache)
    assert engine.translate_texts([text]) == [text]
    assert engine.client.calls == []


def test_translation_keeps_order_and_cardinality(glossary, cache):
    engine = make_engine(echo_responder(), glossary, cache)
    texts = [f"segment number {i} about the warehouse" for i in range(7)]
    out = engine.translate_texts(texts)
    assert len(out) == len(texts)
    assert out == [f"FR:{t}" for t in texts]


def test_batching_splits_into_expected_number_of_calls(glossary, cache):
    engine = make_engine(echo_responder(), glossary, cache, batch_size=10)
    texts = [f"the operator must scan the spool number {i}" for i in range(25)]
    engine.translate_texts(texts)
    assert len(engine.client.calls) == 3
    assert [len(segments_of(call)) for call in engine.client.calls] == [10, 10, 5]


def test_system_block_is_cached_and_identical_across_calls(glossary, cache):
    engine = make_engine(echo_responder(), glossary, cache, batch_size=2)
    engine.translate_texts([f"the delivery note number {i}" for i in range(6)])
    systems = [json.dumps(call["system"], sort_keys=True) for call in engine.client.calls]
    assert len(set(systems)) == 1, "le prefixe systeme doit etre stable pour le cache"
    assert engine.client.calls[0]["system"][0]["cache_control"] == {"type": "ephemeral"}


def test_target_language_travels_in_the_user_message_not_the_system(glossary, cache):
    engine = make_engine(echo_responder(), glossary, cache)
    engine.translate_texts(["the shortage card must be filled"], "fr")
    engine.translate_texts(["karta brakow musi byc wypelniona"], "en")
    systems = [json.dumps(call["system"], sort_keys=True) for call in engine.client.calls]
    assert len(set(systems)) == 1
    assert "FRANCAIS" in engine.client.calls[0]["messages"][0]["content"]
    assert "ANGLAIS" in engine.client.calls[1]["messages"][0]["content"]


# -- cache -----------------------------------------------------------------


def test_cache_prevents_a_second_api_call(glossary, cache):
    engine = make_engine(echo_responder(), glossary, cache)
    text = "the warehouseman releases the material"
    first = engine.translate_texts([text])
    assert len(engine.client.calls) == 1
    second = engine.translate_texts([text])
    assert second == first
    assert len(engine.client.calls) == 1, "un segment deja vu ne doit pas repartir a l'API"
    assert engine.stats.segments_from_cache == 1


def test_duplicate_segments_are_translated_once(glossary, cache):
    engine = make_engine(echo_responder(), glossary, cache)
    texts = ["the batch is closed"] * 5
    out = engine.translate_texts(texts)
    assert len(out) == 5
    assert len(set(out)) == 1
    assert len(segments_of(engine.client.calls[0])) == 1


def test_new_glossary_version_invalidates_the_cache(glossary, cache):
    engine = make_engine(echo_responder(), glossary, cache)
    engine.translate_texts(["the picking proposal is printed"])
    assert len(engine.client.calls) == 1
    engine.glossary.version = "9.9.9"
    engine.translate_texts(["the picking proposal is printed"])
    assert len(engine.client.calls) == 2


def test_cache_survives_a_model_change(glossary, cache):
    first = make_engine(echo_responder(), glossary, cache)
    first.translate_texts(["the transfer proposal is validated"])
    second = TranslationEngine(
        glossary=glossary,
        cache=cache,
        client=FakeClient(echo_responder()),
        model="claude-sonnet-5",
    )
    second.translate_texts(["the transfer proposal is validated"])
    assert second.client.calls == [], "changer de modele ne doit pas tout repayer"


# -- robustesse ------------------------------------------------------------


def test_wrong_cardinality_triggers_a_retry_then_succeeds(glossary, cache):
    state = {"n": 0}
    good = echo_responder()

    def flaky(params):
        state["n"] += 1
        if state["n"] == 1:
            items = segments_of(params)[:-1]  # une traduction manquante
            return json.dumps({"translations": [{"i": i["i"], "t": i["t"]} for i in items]})
        return good(params)

    engine = make_engine(flaky, glossary, cache)
    out = engine.translate_texts(["the spool is scanned", "the batch is closed"])
    assert out == ["FR:the spool is scanned", "FR:the batch is closed"]
    assert engine.stats.retries == 1


def test_persistent_failure_falls_back_to_one_segment_at_a_time(glossary, cache):
    def broken_for_batches(params):
        items = segments_of(params)
        if len(items) > 1:
            return "je ne peux pas repondre en JSON"
        return json.dumps({"translations": [{"i": 0, "t": "FR:" + items[0]["t"]}]})

    engine = make_engine(broken_for_batches, glossary, cache, max_retries=2)
    out = engine.translate_texts(["the first line", "the second line"])
    assert out == ["FR:the first line", "FR:the second line"]
    assert engine.stats.single_segment_fallbacks == 1


def test_unusable_response_keeps_the_source_text_rather_than_losing_it(glossary, cache):
    engine = make_engine(lambda params: "reponse inexploitable", glossary, cache, max_retries=2)
    texts = ["the operator checks the yellow dot"]
    assert engine.translate_texts(texts) == texts


def test_json_is_extracted_from_prose_and_code_fences(glossary, cache):
    def wrapped(params):
        items = segments_of(params)
        body = json.dumps({"translations": [{"i": i["i"], "t": "FR:" + i["t"]} for i in items]})
        return f"Voici la traduction :\n```json\n{body}\n```\nJ'espere que cela convient."

    engine = make_engine(wrapped, glossary, cache)
    assert engine.translate_texts(["the delivery controller signs"]) == [
        "FR:the delivery controller signs"
    ]


def test_out_of_order_indexes_are_realigned(glossary, cache):
    def shuffled(params):
        items = list(reversed(segments_of(params)))
        return json.dumps({"translations": [{"i": i["i"], "t": "FR:" + i["t"]} for i in items]})

    engine = make_engine(shuffled, glossary, cache)
    texts = ["first english sentence here", "second english sentence here"]
    assert engine.translate_texts(texts) == [f"FR:{t}" for t in texts]


def test_duplicate_index_in_response_is_rejected(glossary, cache):
    engine = make_engine(echo_responder(), glossary, cache)
    with pytest.raises(TranslationError):
        engine._parse_translations('{"translations":[{"i":0,"t":"a"},{"i":0,"t":"b"}]}', 2)


def test_missing_translations_field_is_rejected(glossary, cache):
    engine = make_engine(echo_responder(), glossary, cache)
    with pytest.raises(TranslationError):
        engine._parse_translations('{"resultats":[]}', 1)


# -- langues ---------------------------------------------------------------


@pytest.mark.parametrize(
    "text,expected",
    [
        ("Materiał powierzony musi być zwrócony", "pl"),
        ("The warehouse operator shall scan the spool", "en"),
        ("Le magasinier doit scanner la bobine", "fr"),
        ("Instrukcja magazynowa", "pl"),
    ],
)
def test_language_detection(text, expected):
    assert detect_lang(text) == expected


def test_segment_already_in_target_language_is_left_untouched(glossary, cache):
    engine = make_engine(echo_responder(), glossary, cache)
    text = "Le magasinier doit scanner la bobine"
    assert engine.translate_texts([text], "fr") == [text]
    assert engine.client.calls == []


def test_bilingual_keeps_the_source_english_as_the_en_version(glossary, cache):
    engine = make_engine(echo_responder(), glossary, cache)
    source = "The warehouse operator shall scan the spool"
    pairs = engine.translate_bilingual([source])
    assert pairs[0][0] == f"FR:{source}"
    assert pairs[0][1] == source, "l'anglais du redacteur ne doit pas etre reecrit"


def test_bilingual_translates_polish_into_both_languages(glossary, cache):
    engine = make_engine(echo_responder(), glossary, cache)
    source = "Materiał powierzony musi być zwrócony do magazynu"
    fr, en = engine.translate_bilingual([source])[0]
    assert fr == f"FR:{source}"
    assert en == f"FR:{source}"  # le double repond a l'identique, seul le routage compte
    assert len(engine.client.calls) == 2


# -- Batch API -------------------------------------------------------------


def test_batch_api_reassembles_results_by_custom_id(glossary, cache):
    engine = make_engine(echo_responder(), glossary, cache, batch_size=3)
    texts = [f"the english sentence number {i} is here" for i in range(7)]
    out = engine.translate_texts(texts, use_batch_api=True)
    assert out == [f"FR:{t}" for t in texts]
    assert len(engine.client.messages.batches.submitted[0]) == 3


# -- estimation ------------------------------------------------------------


def test_estimate_excludes_cached_and_protected_segments(glossary, cache):
    engine = make_engine(echo_responder(), glossary, cache)
    texts = ["the warehouse is closed", "RS_GM_IM_000003", "the batch is open"]
    before = engine.estimate(texts)
    assert before.input_tokens > 0
    engine.translate_texts(texts)
    after = engine.estimate(texts)
    assert after.input_tokens == 0, "tout est en cache : l'estimation doit tomber a zero"
    assert after.usd == 0


def test_estimate_applies_the_batch_discount(glossary, cache):
    engine = make_engine(echo_responder(), glossary, cache)
    texts = [f"the delivery note number {i} must be signed" for i in range(50)]
    sync = engine.estimate(texts, batch=False)
    batched = engine.estimate(texts, batch=True)
    assert batched.usd == pytest.approx(sync.usd / 2)
