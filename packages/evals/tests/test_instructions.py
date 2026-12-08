from __future__ import annotations

import typing

import pytest
from llm_evals.scoring.instructions import (
    AnyInstruction,
    BulletPoints,
    EndsWith,
    ForbiddenWords,
    Highlights,
    Instruction,
    KeywordCount,
    Lowercase,
    MarkdownTable,
    MaxWords,
    MinWords,
    NoCommas,
    NumberedList,
    Paragraphs,
    Placeholders,
    Postscript,
    Quoted,
    Sections,
    StartsWith,
    Title,
    Uppercase,
    count_words,
    render_prompt,
    score_instructions,
)
from pydantic import TypeAdapter

TABLE = """Here is the comparison:

| Language | Typing |
|:---|---:|
| Python | dynamic |
| Go | static |
"""

# (instruction, passing response, failing response, expected problem for the failing one)
CASES: list[tuple[Instruction, str, str, str]] = [
    (BulletPoints(n=2), "Intro:\n- one\n* two", "- one\n- two\n- three", "3 bullet points"),
    (BulletPoints(n=1), "  + nested ok", "**bold** is not a bullet", "0 bullet points"),
    (NumberedList(n=3), "1. a\n2) b\n3. c", "1. a\n2. b", "2 numbered items"),
    (Lowercase(), "all quiet here.", "all quiet Here.", "1 capital letter(s), e.g. 'H'"),
    (Uppercase(), "LOUD, CLEAR, 100%!", "LOUD but not all", "lowercase letter(s)"),
    (
        KeywordCount(keyword="grid", at_least=2),
        "The Grid is a grid.",
        "Grids are not a grid.",
        "'grid' appears 1 time(s)",
    ),
    (ForbiddenWords(words=["rain", "storm"]), "Drizzle and rainfall.", "Rain!", "rain"),
    (MaxWords(n=5), "It's a well-known fact.", "one two three four five six", "6 words"),
    (MinWords(n=3), "one two three", "one two", "2 words, minimum 3"),
    (StartsWith(phrase="Dear landlord"), "  Dear landlord,\nhi", "Hello landlord", "starts with"),
    (
        EndsWith(phrase="Let's ship it!"),
        "Ready? Let\u2019s ship it!\n",
        "Let's ship it! Now.",
        "ends",
    ),
    (NoCommas(), "N