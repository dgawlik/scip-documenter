"""Programmatic per-file function-calling harness backed by the Google GenAI SDK."""

from __future__ import annotations

from typing import Any

from google import genai
from google.genai import types

from scip_documenter.harness.base import AgentHarness, HarnessResult
from scip_documenter.models import TokenUsage
from scip_documenter.pricing import record_usage
from scip_documenter.tools import TOOL_SPECS, FileToolExecutor


def _gemini_tool_declarations() -> list[types.Tool]:
    declarations = [
        types.FunctionDeclaration(
            name=spec.name,
            description=spec.description,
            parameters_json_schema=spec.parameters,
        )
        for spec in TOOL_SPECS
    ]
    return [types.Tool(function_declarations=declarations)]


class GeminiHarness(AgentHarness):
    """Fresh Google Gemini function-calling agent for documenting one file."""

    def run(
        self,
        system_prompt: str,
        user_prompt: str,
        executor: FileToolExecutor,
    ) -> HarnessResult:
        client = genai.Client(api_key=self.api_key)
        tools = _gemini_tool_declarations()

        contents: list[types.Content] = [
            types.Content(role="user", parts=[types.Part.from_text(text=user_prompt)])
        ]
        config = types.GenerateContentConfig(
            system_instruction=system_prompt,
            tools=tools,
            temperature=self.temperature,
        )

        usage = TokenUsage()
        nudged_to_write = False
        final_text = ""

        for _ in range(self.max_turns):
            response = client.models.generate_content(
                model=self.model,
                contents=contents,
                config=config,
            )

            meta = getattr(response, "usage_metadata", None)
            if meta is not None:
                in_tok = int(getattr(meta, "prompt_token_count", 0) or 0)
                out_tok = int(getattr(meta, "candidates_token_count", 0) or 0)
                cached_tok = int(getattr(meta, "cached_content_token_count", 0) or 0)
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

            candidates = getattr(response, "candidates", None) or []
            if candidates and candidates[0].content is not None:
                contents.append(candidates[0].content)

            fn_calls = getattr(response, "function_calls", None) or []
            if fn_calls:
                response_parts: list[types.Part] = []
                for call in fn_calls:
                    usage.tool_calls += 1
                    args: dict[str, Any] = dict(call.args) if call.args else {}
                    tool_output = executor.execute(call.name, args)
                    response_parts.append(
                        types.Part.from_function_response(
                            name=call.name,
                            response={"result": tool_output},
                        )
                    )
                contents.append(types.Content(role="user", parts=response_parts))
                continue

            final_text = (getattr(response, "text", None) or "").strip()
            if not executor.file_written and not nudged_to_write:
                nudged_to_write = True
                contents.append(
                    types.Content(
                        role="user",
                        parts=[
                            types.Part.from_text(
                                text=(
                                    "You have not called `write_documented_file` yet. "
                                    "Please call `write_documented_file` now with the complete "
                                    "documented file contents (or explain clearly if no changes are needed)."
                                )
                            )
                        ],
                    )
                )
                continue
            break

        return HarnessResult(
            file_written=executor.file_written,
            summary=executor.write_summary or final_text,
            usage=usage,
        )
