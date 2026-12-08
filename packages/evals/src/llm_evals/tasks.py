"""Tasks: how to prompt for a suite's items and how to score the replies.

A suite is data; a task is one way of running it. Most suites have exactly one task. The
JSON suite has two that send identical prompts and differ only in decoding: free-form
(``json/prompted``) and grammar-constrained via ``response_format`` (``json/constrained``).
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any, ClassVar

from llm_evals.client import ChatRequest
from llm_evals.reply import Reply
from llm_evals.scoring import Score
from llm_evals.scoring.choice import letters, score_choice
from llm_evals.scoring.instructions import render_prompt, score_instructions
from llm_evals.scoring.numeric import score_number
from llm_evals.scoring.structured import score_json
from llm_evals.scoring.tools import score_tool_calls
from llm_evals.suite import (
    ChoiceItem,
    ChoiceSuite,
    InstructionItem,
    InstructionsSuite,
    Item,
    JsonItem,
    JsonSuite,
    MathItem,
    MathSuite,
    Suite,
    SuiteBase,
    ToolItem,
    ToolsSuite,
)

ANSWER_NUMBER = (
    "Solve the problem step by step. Then give the final answer as a single number.\n"
)


class Task(ABC):
    suite: Suite
    items: Sequence[Item]

    @abstractmethod
    def request(self, item: Item) -> ChatRequest: ...

    @abstractmethod
    def score(self, item: Item, reply: Reply) -> Score: ...

    def aggregate(self, scores: list[Score]) -> dict[str, Any]:
        return {"n": len(scores)}


class MathTask(Task):
    def __init__(self, suite: MathSuite, items: Sequence[MathItem]):
        self.suite = suite
        self.items = items

    def request(self, item: MathItem) -> ChatRequest:
        return ChatRequest(self.suite.system + "\n" + ANSWER_NUMBER, item.prompt)

    def score(self, item: MathItem, reply: Reply) -> Score:
        return score_number(reply.content, item.answer)


class ChoiceTask(Task):
    def __init__(self, suite: ChoiceSuite, items: Sequence[ChoiceItem]):
        self.suite = suite
        self.items = items

    def request(self, item: ChoiceItem) -> ChatRequest:
        return ChatRequest(self.suite.system, item.prompt)

    def score(self, item: ChoiceItem, reply: Reply) -> Score:
        return score_choice(reply.content, item.answer, n_options=len(item.options))


class JsonTask(Task):
    def __init__(self, suite: JsonSuite, items: Sequence[JsonItem], constrained: bool = False):
        self.suite = suite
        self.items = items
        self.constrained = constrained

    def request(self, item: JsonItem) -> ChatRequest:
        if self.constrained:
            return ChatRequest(
                self.suite.system,
                item.prompt,
                response_format={"type": "json_object"},
            )
        return ChatRequest(self.suite.system, item.prompt)

    def score(self, item: JsonItem, reply: Reply) -> Score:
        return score_json(reply.content, item.schema)


class ToolsTask(Task):
    def __init__(self, suite: ToolsSuite):
        self.suite = suite
        self.items = suite.items

    def request(self, item: ToolItem) -> ChatRequest:
        return ChatRequest(self.suite.system, item.prompt, tools=item.tools or self.suite.tools)

    def score(self, item: ToolItem, reply: Reply) -> Score:
        return score_tool_calls(reply.tool_calls, item.calls)


class InstructionsTask(Task):
    def __init__(self, suite: InstructionsSuite, items: Sequence[InstructionItem]):
        self.suite = suite
        self.items = items

    def request(self, item: InstructionItem) -> ChatRequest:
        return ChatRequest(self.suite.system, render_prompt(item.task, item.instructions))

    def score(self, item: InstructionItem, reply: Reply) -> Score:
        return score_instructions(reply.content, item.instructions)


def tasks_for(suite: Suite) -> list[Task[Any]]:
    match suite:
        case MathSuite():
            return [MathTask(suite, suite.items)]
        case ChoiceSuite():
            return [ChoiceTask(suite, suite.items)]
        case JsonSuite():
            return [JsonTask(suite, constrained=False), JsonTask(suite, constrained=True)]
        case ToolsSuite():
            return [ToolsTask(suite)]
        case InstructionsSuite():
            return [InstructionsTask(suite, suite.items)]
