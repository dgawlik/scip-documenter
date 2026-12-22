"""Programmatic per-file tool-calling harness backed by the OpenAI SDK."""

from __future__ import annotations

import json
from typing import Any

from openai import OpenAI

from scip_documenter.harness.base import AgentHarness, HarnessResult
from scip_documenter.models import TokenUsage
from scip_documenter.pricing import record_usage
from scip_documenter.tools import TOOL_SPECS, FileToolExecutor


def _openai_tool_definitions() -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": spec.name,
                "description": spec.description,
                "parameters": spec.parameters,
            },
        }
        for spec in TOOL_SPECS
    ]


class OpenAIHarness(AgentHarness):
    """Fresh OpenAI Chat Completions tool-calling agent for documenting one file."""

    def __init__(
        self,
        model: str,
        api_key: str,
        max_turns: int = 12,
        temperature: float = 0.2,
        base_url: str | None = None,
    ) -> None:
        super().__init__(
            model=model,
            api_key=api_key,
            max_turns=max_turns,
            temperature=temperature,
        )
        self.base_url = base_url

    def run(
        self,
        system_prompt: str,
        user_prompt: str,
        executor: FileToolExecutor,
    ) -> HarnessResult:
        client_kwargs: dict[str, Any] = {"api_key": self.api_key}
        if self.base_url:
            client_kwargs["base_url"] = self.base_url
        client = OpenAI(**client_kwargs)

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        tools = _openai_tool_definitions()
        usage = TokenUsage()
        nudged_to_write = False
        final_text = ""

        for _ in range(self.max_turns):
            req_kwargs: dict[str, Any] = {
                "model": self.model,
                "messages": messages,
                "tools": tools,
                "tool_choice": "auto",
            }
            # Reasoning models (o1/o3/o4/gpt-5/gpt-6 series) may reject custom temperature.
            model_lower = self.model.lower()
            if not (model_lower.startswith(("o1", "o3", "o4", "gpt-5", "gpt-6"))):
                req_kwargs["temperature"] = self.temperature

            response = client.chat.completions.create(**req_kwargs)

            if response.usage is not None:
                in_tok = int(getattr(response.usage, "prompt_tokens", 0) or 0)
                out_tok = int(getattr(response.usage, "completion_tokens", 0) or 0)
                cached_tok = 0
                details = getattr(response.usage, "prompt_tokens_details", None)
                if details is not None:
                    cached_tok = int(getattr(details, "cached_tokens", 0) or 0)
                record_usage(
                    usage,
                    model=self.model,
                    input_tokens=in_tok,
                    output_tokens=out_tok,
                    cached_tokens=cached_tok,
                    api_calls=1,
                )
            else:
                usage.api_calls += 1

            choice = response.choices[0]
            msg = choice.message
            tool_calls = msg.tool_calls or []

            assistant_entry: dict[str, Any] = {
                "role": "assistant",
                "content": msg.content or "",
            }
            if tool_calls:
                assistant_entry["tool_calls"] = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments or "{}",
                        },
                    }
                    for tc in tool_calls
                ]
            messages.append(assistant_entry)

            if tool_calls:
                for tc in tool_calls:
                    usage.tool_calls += 1
                    try:
                        parsed_args = json.loads(tc.function.arguments or "{}")
                        if not isinstance(parsed_args, dict):
                            parsed_args = {}
                    except json.JSONDecodeError:
                        parsed_args = {}
                    tool_output = executor.execute(tc.function.name, parsed_args)
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "content": tool_output,
                        }
                    )
                continue

            final_text = (msg.content or "").strip()
            if not executor.file_written and not nudged_to_write:
                nudged_to_write = True
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "You have not called `write_documented_file` yet. "
                            "Please call `write_documented_file` now with the complete documented "
                            "file contents (or explain clearly if no documentation changes are needed)."
                        ),
                    }
                )
                continue
            break

        return HarnessResult(
            file_written=executor.file_written,
            summary=executor.write_summary or final_text,
            usage=usage,
        )
