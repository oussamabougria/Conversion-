"""Tarifs API, pour que `motherson estimate` chiffre un lot AVANT de le lancer.

Tarifs Anthropic first-party en dollars par million de tokens, releves sur
https://docs.claude.com/en/docs/about-claude/models et la page pricing.
Un tarif inconnu ne bloque rien : l'estimation renvoie None et le CLI le dit.
"""

from __future__ import annotations

from dataclasses import dataclass

# $ / MTok (entree, sortie)
PRICES: dict[str, tuple[float, float]] = {
    "claude-haiku-4-5": (1.00, 5.00),
    "claude-sonnet-5": (3.00, 15.00),
    "claude-sonnet-4-6": (3.00, 15.00),
    "claude-opus-5": (5.00, 25.00),
    "claude-opus-4-8": (5.00, 25.00),
    "claude-opus-4-7": (5.00, 25.00),
    "claude-opus-4-6": (5.00, 25.00),
    "claude-fable-5": (10.00, 50.00),
}

# Multiplicateurs officiels du prix d'entree.
CACHE_WRITE_MULTIPLIER = 1.25  # ecriture dans le cache de prompt
CACHE_READ_MULTIPLIER = 0.10  # lecture depuis le cache de prompt
BATCH_MULTIPLIER = 0.50  # Batch API : -50 % sur tout


@dataclass
class CostEstimate:
    model: str
    input_tokens: int
    output_tokens: int
    cached_input_tokens: int = 0
    batch: bool = False

    @property
    def known_pricing(self) -> bool:
        return self.model in PRICES

    @property
    def usd(self) -> float | None:
        if not self.known_pricing:
            return None
        price_in, price_out = PRICES[self.model]
        multiplier = BATCH_MULTIPLIER if self.batch else 1.0
        fresh_in = max(self.input_tokens - self.cached_input_tokens, 0)
        cost = (
            fresh_in * price_in
            + self.cached_input_tokens * price_in * CACHE_READ_MULTIPLIER
            + self.output_tokens * price_out
        ) / 1_000_000
        return cost * multiplier

    def as_dict(self) -> dict:
        return {
            "model": self.model,
            "input_tokens": self.input_tokens,
            "cached_input_tokens": self.cached_input_tokens,
            "output_tokens": self.output_tokens,
            "batch": self.batch,
            "usd": None if self.usd is None else round(self.usd, 4),
        }


def price_of(model: str) -> tuple[float, float] | None:
    return PRICES.get(model)


def usage_cost(model: str, usage, batch: bool = False) -> float | None:
    """Cout reel d'une reponse API, a partir de son objet `usage`."""
    if model not in PRICES:
        return None
    price_in, price_out = PRICES[model]
    multiplier = BATCH_MULTIPLIER if batch else 1.0
    fresh = getattr(usage, "input_tokens", 0) or 0
    cache_read = getattr(usage, "cache_read_input_tokens", 0) or 0
    cache_write = getattr(usage, "cache_creation_input_tokens", 0) or 0
    out = getattr(usage, "output_tokens", 0) or 0
    cost = (
        fresh * price_in
        + cache_read * price_in * CACHE_READ_MULTIPLIER
        + cache_write * price_in * CACHE_WRITE_MULTIPLIER
        + out * price_out
    ) / 1_000_000
    return cost * multiplier
