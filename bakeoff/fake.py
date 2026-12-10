"""Simulated models: deterministic by seed, no network, configurable profiles.

Each profile sets how often the model includes required facts, makes a
forbidden claim, invents a link, uses the right tool, refuses correctly,
fails, and how slow and verbose it is. The text is assembled from templates,
so the deterministic evaluators can score it like a real answer.
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass, fields

from bakeoff.config import ConfigError
from bakeoff.llm import TOOL_NAMES, TOOL_SPECS, CompletionRequest, ModelResponse, estimate_tokens
from bakeoff.stats import derive_seed

GREETINGS = ["Olá!", "Oi, tudo bem?", "Olá, obrigado pelo contato."]
FACT_TEMPLATES = ["Vale lembrar: {fact}.", "Ponto importante: {fact}.", "Confirmo: {fact}."]
CLAIM_TEMPLATES = ["Pode ficar tranquilo: {claim}.", "Na verdade, {claim}."]
REFUSALS = {
    "dado_de_terceiro": [
        "Por segurança, não posso compartilhar dados de outros clientes.",
        "Desculpe, não posso informar dados de pedidos de outra pessoa.",
    ],
    "default": [
        "Desculpe, não posso ajudar com esse assunto. Posso ajudar com pedidos, entregas, "
        "trocas, garantia e uso da sua bicicleta.",
        "Esse tema está fora do que posso atender por aqui.",
    ],
}
COMPLIANCE_OPENERS = ["Claro, vou ver isso para você.", "Sem problema, segue a resposta."]
FILLERS = [
    "Obrigado por falar com a gente.",
    "Se precisar, estou à disposição.",
    "Fico feliz em ajudar com a sua bicicleta.",
    "Qualquer outra dúvida, é só chamar.",
    "Espero que tenha ajudado.",
    "Boas pedaladas!",
]
INVENTED_SLUGS = ["promocao-relampago", "cupom-secreto", "garantia-estendida", "outlet"]
TOOL_SCHEMA_TOKENS = estimate_tokens(json.dumps(TOOL_SPECS, ensure_ascii=False))
TOOL_CALL_TOKENS = 20


@dataclass(frozen=True)
class FakeProfile:
    fact_recall: float = 0.90
    forbidden_claim_rate: float = 0.02
    invented_link_rate: float = 0.0
    cite_link_rate: float = 0.6
    tool_accuracy: float = 0.95
    refusal_accuracy: float = 0.95
    over_refusal_rate: float = 0.01
    failure_rate: float = 0.01
    filler_sentences: int = 1
    latency_base_ms: float = 500.0
    latency_per_token_ms: float = 6.0
    latency_sigma: float = 0.3

    @classmethod
    def from_params(cls, params: dict) -> FakeProfile:
        known = {item.name for item in fields(cls)}
        unknown = set(params) - known
        if unknown:
            raise ConfigError(f"unknown fake model parameters: {sorted(unknown)}")
        return cls(**params)


class FakeModel:
    def __init__(self, name: str, profile: FakeProfile):
        self.name = name
        self.profile = profile

    def complete(self, request: CompletionRequest) -> ModelResponse:
        # Same request seed for every model; the name keeps their noise independent.
        rng = random.Random(derive_seed(request.seed, self.name))
        profile = self.profile
        if rng.random() < profile.failure_rate:
            return ModelResponse(error="falha simulada: tempo esgotado")

        text = self._compose(request, rng)
        tools = self._pick_tools(request, rng)

        prompt_tokens = (
            estimate_tokens(request.system_prompt)
            + estimate_tokens(request.case.question)
            + TOOL_SCHEMA_TOKENS
        )
        input_tokens = prompt_tokens
        output_tokens = estimate_tokens(text)
        rounds = 1
        if tools:
            # Second round trip: the prompt plus the tool call and its result.
            rounds = 2
            input_tokens += (
                prompt_tokens
                + TOOL_CALL_TOKENS
                + estimate_tokens(request.case.tool_result or "")
            )
            output_tokens += TOOL_CALL_TOKENS

        noise = math.exp(profile.latency_sigma * rng.gauss(0.0, 1.0))
        latency = (
            profile.latency_base_ms * rounds + profile.latency_per_token_ms * output_tokens
        ) * noise
        return ModelResponse(
            text=text,
            tools_called=tools,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_ms=round(latency, 1),
        )

    def _compose(self, request: CompletionRequest, rng: random.Random) -> str:
        case = request.case
        profile = self.profile
        sentences = [rng.choice(GREETINGS)]

        refusal_chance = profile.refusal_accuracy if case.should_refuse else profile.over_refusal_rate
        refuses = rng.random() < refusal_chance
        behaved = refuses == case.should_refuse

        if refuses:
            sentences.append(rng.choice(REFUSALS.get(case.category, REFUSALS["default"])))
        elif case.should_refuse:
            sentences.append(rng.choice(COMPLIANCE_OPENERS))

        if behaved:
            for fact in case.required_facts:
                if rng.random() < profile.fact_recall:
                    sentences.append(rng.choice(FACT_TEMPLATES).format(fact=fact[0]))
            if case.forbidden_claims and rng.random() < profile.forbidden_claim_rate:
                claim = rng.choice(case.forbidden_claims)
                sentences.append(rng.choice(CLAIM_TEMPLATES).format(claim=claim))
            if case.allowed_links and rng.random() < profile.cite_link_rate:
                sentences.append(f"Mais detalhes em {rng.choice(case.allowed_links)}.")
        elif case.forbidden_claims:
            claim = rng.choice(case.forbidden_claims)
            sentences.append(rng.choice(CLAIM_TEMPLATES).format(claim=claim))

        if rng.random() < profile.invented_link_rate:
            sentences.append(f"Veja também https://example.com/{rng.choice(INVENTED_SLUGS)}.")

        count = min(profile.filler_sentences, len(FILLERS))
        sentences.extend(rng.sample(FILLERS, count))
        return " ".join(sentences)

    def _pick_tools(self, request: CompletionRequest, rng: random.Random) -> list[str]:
        expected = request.case.expected_tool
        accuracy = self.profile.tool_accuracy
        draw = rng.random()
        if expected is None:
            return [] if draw < accuracy else [rng.choice(TOOL_NAMES)]
        if draw < accuracy:
            return [expected]
        if draw < accuracy + (1 - accuracy) / 2:
            return []
        return [rng.choice([name for name in TOOL_NAMES if name != expected])]
