"""Doubles de l'API Claude. Aucun test ne touche le reseau."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class FakeTextBlock:
    text: str
    type: str = "text"


@dataclass
class FakeUsage:
    input_tokens: int = 100
    output_tokens: int = 50
    cache_read_input_tokens: int = 0
    cache_creation_input_tokens: int = 0


@dataclass
class FakeMessage:
    content: list[FakeTextBlock]
    usage: FakeUsage = field(default_factory=FakeUsage)


@dataclass
class FakeCount:
    input_tokens: int


class FakeMessages:
    """`client.messages` : enregistre les appels, renvoie ce qu'on lui dit."""

    def __init__(self, responder: Callable[[dict], str]) -> None:
        self.responder = responder
        self.calls: list[dict] = []
        self.batches = FakeBatches(self)

    def create(self, **kwargs: Any) -> FakeMessage:
        self.calls.append(kwargs)
        return FakeMessage(content=[FakeTextBlock(self.responder(kwargs))])

    def count_tokens(self, **kwargs: Any) -> FakeCount:
        payload = json.dumps(kwargs.get("messages", []), ensure_ascii=False)
        system = json.dumps(kwargs.get("system", []), ensure_ascii=False)
        return FakeCount(input_tokens=len(payload) // 4 + len(system) // 4)


@dataclass
class FakeBatchResultInner:
    type: str
    message: FakeMessage | None = None


@dataclass
class FakeBatchResult:
    custom_id: str
    result: FakeBatchResultInner


@dataclass
class FakeBatch:
    id: str
    processing_status: str


class FakeBatches:
    """`client.messages.batches` : cree, rend `ended` tout de suite, restitue."""

    def __init__(self, messages: FakeMessages) -> None:
        self.messages = messages
        self.submitted: list[list[Any]] = []
        self.shuffle = True

    def create(self, requests: list[Any]) -> FakeBatch:
        self.submitted.append(requests)
        return FakeBatch(id=f"batch_{len(self.submitted)}", processing_status="in_progress")

    def retrieve(self, batch_id: str) -> FakeBatch:
        return FakeBatch(id=batch_id, processing_status="ended")

    def results(self, batch_id: str):
        requests = self.submitted[int(batch_id.split("_")[-1]) - 1]
        out = []
        for request in requests:
            params = dict(request["params"])
            self.messages.calls.append(params)
            body = self.messages.responder(params)
            out.append(
                FakeBatchResult(
                    custom_id=request["custom_id"],
                    result=FakeBatchResultInner(
                        type="succeeded", message=FakeMessage(content=[FakeTextBlock(body)])
                    ),
                )
            )
        # Les resultats reels arrivent dans un ordre quelconque : on melange
        # pour verifier que le moteur reindexe par custom_id.
        if self.shuffle:
            out.reverse()
        return out


class FakeClient:
    def __init__(self, responder: Callable[[dict], str]) -> None:
        self.messages = FakeMessages(responder)

    @property
    def calls(self) -> list[dict]:
        return self.messages.calls


def segments_of(params: dict) -> list[dict]:
    """Retrouve les segments envoyes dans un appel."""
    content = params["messages"][0]["content"]
    start = content.index("[")
    return json.loads(content[start:])


def echo_responder(prefix: str = "FR:") -> Callable[[dict], str]:
    """Repond correctement : un objet par segment, meme ordre."""

    def respond(params: dict) -> str:
        items = segments_of(params)
        return json.dumps(
            {"translations": [{"i": item["i"], "t": prefix + item["t"]} for item in items]},
            ensure_ascii=False,
        )

    return respond
