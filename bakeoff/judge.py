"""Optional LLM-as-judge. Only runs with a real provider model.

The judge score is reported in its own column and does not change the
deterministic score used by the decision rule.
"""

from __future__ import annotations

import re

from bakeoff.cases import Case

JUDGE_INSTRUCTIONS = (
    "Você avalia respostas do atendimento de uma loja de bicicletas fictícia. "
    "Dê uma nota de 0 a 10 considerando se a resposta segue a política, se está correta, "
    "clara e educada. Responda só com JSON no formato {\"nota\": <número>}."
)
NUMBER = re.compile(r"\d+(?:[.,]\d+)?")


class LlmJudge:
    def __init__(self, model, policy: str):
        self.model = model
        self.policy = policy

    def score(self, case: Case, answer: str) -> float | None:
        messages = [
            {"role": "system", "content": JUDGE_INSTRUCTIONS},
            {
                "role": "user",
                "content": f"Política:\n{self.policy}\n\nPergunta: {case.question}\n\nResposta: {answer}",
            },
        ]
        try:
            data = self.model.chat(messages, temperature=0.0, max_tokens=50)
            content = data["choices"][0]["message"]["content"] or ""
        except Exception:  # noqa: BLE001 - a judge failure must not stop the run
            return None
        match = NUMBER.search(content)
        if not match:
            return None
        value = float(match.group().replace(",", "."))
        return min(max(value / 10, 0.0), 1.0)
