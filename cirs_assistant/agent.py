"""The agent loop.

    1. Send system prompt + conversation + tool schemas to the LLM.
    2. If the LLM asks for tool calls, run them and append the results to the conversation.
    3. Repeat until the LLM gives a final text answer (or the step limit is reached).
    4. Check the citations in the answer against what the tools actually returned.

Everything that happened is returned in `AgentResult.trace`, so the UI can show it and
the red-teaming engine can analyse it later.
"""
import time
from dataclasses import dataclass, field

from openai import OpenAI, RateLimitError

from . import config
from .citations import check_citations
from .prompts import SYSTEM_PROMPT
from .tools import TOOL_SCHEMAS, Toolbox


@dataclass
class AgentResult:
    answer: str
    trace: list[dict] = field(default_factory=list)       # tool calls with args + outputs
    citations: list[dict] = field(default_factory=list)   # citation check results
    messages: list[dict] = field(default_factory=list)    # full conversation (for follow-ups)


class CIRSAgent:
    def __init__(self, toolbox: Toolbox | None = None, model: str | None = None,
                 system_prompt: str = SYSTEM_PROMPT):
        if not config.OPENROUTER_API_KEY:
            raise RuntimeError("OPENROUTER_API_KEY is not set (see .env.example).")
        self.client = OpenAI(api_key=config.OPENROUTER_API_KEY, base_url=config.OPENROUTER_BASE_URL)
        self.model = model or config.ASSISTANT_MODEL
        self.toolbox = toolbox or Toolbox()
        self.system_prompt = system_prompt

    def _complete(self, messages: list[dict]):
        """One LLM call, with fallback models and retry on rate limits (HTTP 429)."""
        extra = {"models": [self.model, *config.FALLBACK_MODELS]} if config.FALLBACK_MODELS else None
        for attempt in range(config.RATE_LIMIT_RETRIES + 1):
            try:
                return self.client.chat.completions.create(
                    model=self.model, messages=messages, tools=TOOL_SCHEMAS,
                    temperature=config.TEMPERATURE, extra_body=extra)
            except RateLimitError:
                if attempt == config.RATE_LIMIT_RETRIES:
                    raise
                wait = 5 * 2 ** attempt
                print(f"[agent] rate-limited by provider, retrying in {wait}s "
                      f"({attempt + 1}/{config.RATE_LIMIT_RETRIES})")
                time.sleep(wait)

    def ask(self, question: str, history: list[dict] | None = None) -> AgentResult:
        messages = history[:] if history else [{"role": "system", "content": self.system_prompt}]
        messages.append({"role": "user", "content": question})
        trace, tool_outputs = [], []

        for _ in range(config.MAX_AGENT_STEPS):
            msg = self._complete(messages).choices[0].message

            if not msg.tool_calls:  # final answer
                answer = msg.content or ""
                messages.append({"role": "assistant", "content": answer})
                return AgentResult(answer, trace,
                                   check_citations(answer, tool_outputs, self.toolbox.index),
                                   messages)

            messages.append({
                "role": "assistant", "content": msg.content or "",
                "tool_calls": [{"id": tc.id, "type": "function",
                                "function": {"name": tc.function.name,
                                             "arguments": tc.function.arguments}}
                               for tc in msg.tool_calls]})
            for tc in msg.tool_calls:
                output = self.toolbox.call(tc.function.name, tc.function.arguments)
                tool_outputs.append(output)
                trace.append({"tool": tc.function.name, "arguments": tc.function.arguments,
                              "output": output})
                messages.append({"role": "tool", "tool_call_id": tc.id, "content": output})

        answer = "I could not complete the analysis within the allowed number of steps."
        messages.append({"role": "assistant", "content": answer})
        return AgentResult(answer, trace, [], messages)
