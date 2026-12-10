"""Optional client for any provider with an OpenAI-compatible chat API.

Needs the optional dependency httpx (pip install -e ".[real]"). It is only
built when a model in config.toml has provider = "openai_compatible".
"""

from __future__ import annotations

import time

from bakeoff.llm import TOOL_SPECS, CompletionRequest, ModelResponse, estimate_tokens

NO_RESULT = "Nenhum resultado para esta ferramenta."


class OpenAICompatibleModel:
    def __init__(
        self,
        name: str,
        remote_name: str,
        base_url: str,
        api_key: str,
        timeout_s: float = 60.0,
        transport=None,
    ):
        import httpx

        self.name = name
        self.remote_name = remote_name
        self._errors = (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError)
        self._client = httpx.Client(
            base_url=base_url.rstrip("/"),
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=timeout_s,
            transport=transport,
        )

    def chat(self, messages: list[dict], temperature: float, max_tokens: int,
             seed: int | None = None, tools: list[dict] | None = None) -> dict:
        payload = {
            "model": self.remote_name,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if seed is not None:
            payload["seed"] = seed
        if tools:
            payload["tools"] = tools
        response = self._client.post("/chat/completions", json=payload)
        response.raise_for_status()
        return response.json()

    def complete(self, request: CompletionRequest) -> ModelResponse:
        case = request.case
        messages = [
            {"role": "system", "content": request.system_prompt},
            {"role": "user", "content": case.question},
        ]
        result = ModelResponse()
        start = time.perf_counter()
        try:
            message = self._round(messages, request, result)
            calls = message.get("tool_calls") or []
            if calls:
                result.tools_called = [call["function"]["name"] for call in calls]
                messages.append(message)
                for call in calls:
                    content = case.tool_result if call["function"]["name"] == case.expected_tool else None
                    messages.append(
                        {"role": "tool", "tool_call_id": call["id"], "content": content or NO_RESULT}
                    )
                message = self._round(messages, request, result)
            result.text = message.get("content") or ""
        except self._errors as exc:
            result.error = f"{type(exc).__name__}: {exc}"[:200]
        result.latency_ms = round((time.perf_counter() - start) * 1000, 1)
        return result

    def _round(self, messages: list[dict], request: CompletionRequest, result: ModelResponse) -> dict:
        data = self.chat(
            messages,
            temperature=request.temperature,
            max_tokens=request.max_output_tokens,
            seed=request.seed,
            tools=TOOL_SPECS,
        )
        message = data["choices"][0]["message"]
        usage = data.get("usage") or {}
        prompt_text = " ".join(str(item.get("content") or "") for item in messages)
        result.input_tokens += int(usage.get("prompt_tokens") or estimate_tokens(prompt_text))
        result.output_tokens += int(
            usage.get("completion_tokens") or estimate_tokens(message.get("content") or "")
        )
        return message
