# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Open-ended counted repetitions in structural-tag regexes are rewritten to equivalent `+`/`*` forms.

xgrammar <= 0.2.9 builds token masks for `X{n,}` about 5,000x slower than for the equivalent `X...X+`, which stalls
every decode step of a batch that holds a constrained tool call. The rewrite must change only those quantifiers and
must accept exactly the same strings.
"""

import itertools
import json
import re

import pytest

from dynamo.common.utils import structural_tag as st

pytestmark = [
    pytest.mark.unit,
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
]

A = r"(?:[^<]|<[^|])"

CASES = [
    (A + "{1,}", A + "+", 1),
    (A + "{0,}", A + "*", 1),
    (A + "{2,}", A + A + "+", 1),
    (A + "{3,}", A + A + A + "+", 1),
    ("x" + A + "{1,}y", "x" + A + "+y", 1),
    (A + "{1,80}", A + "{1,80}", 0),  # bounded: unchanged
    (A + "*", A + "*", 0),
    ("[1-9][0-9]*", "[1-9][0-9]*", 0),
    ("[a-z]{2,}", "[a-z][a-z]+", 1),
    (r"\d{1,}", r"\d+", 1),
    (r"a\{1,}", r"a\{1,}", 0),  # escaped brace: not a quantifier
    ("ab{1,}", "ab+", 1),  # quantifier binds to the last char only
    ("(?:ab|c)" + "{1,}" + "z", "(?:ab|c)+z", 1),
    ("(?:[)]|x){1,}", "(?:[)]|x)+", 1),  # ')' inside a class
]


def _corpus():
    alphabet = ["a", "b", "c", "x", "y", "z", "1", "<", "|", ">", ")"]
    for n in range(0, 6):
        for t in itertools.product(alphabet, repeat=n):
            yield "".join(t)


_STRINGS = list(_corpus())


@pytest.mark.parametrize(("src", "want", "want_n"), CASES)
def test_rewrite_and_language_equivalence(src, want, want_n):
    got, n = st.normalize_pattern(src)
    assert (got, n) == (want, want_n)
    a, b = re.compile(src), re.compile(got)
    diff = [s for s in _STRINGS if bool(a.fullmatch(s)) != bool(b.fullmatch(s))]
    assert not diff, diff[:3]


def _tag():
    return {
        "type": "triggered_tags",
        "tags": [
            {
                "begin": "<|tool_call_begin|>",
                "content": {"type": "regex", "pattern": A + "{1,}"},
                "end": "<|tool_call_end|>",
            }
        ],
    }


def test_serialize_rewrites_dict_and_string(monkeypatch):
    monkeypatch.setattr(st, "_NORMALIZE", True)
    out = json.loads(st.serialize_structural_tag(_tag()))
    assert out["tags"][0]["content"]["pattern"] == A + "+"
    out = json.loads(st.serialize_structural_tag(json.dumps(_tag())))
    assert out["tags"][0]["content"]["pattern"] == A + "+"


def test_serialize_leaves_string_without_open_repetition_untouched(monkeypatch):
    monkeypatch.setattr(st, "_NORMALIZE", True)
    raw = json.dumps({"type": "regex", "pattern": "[a-z]{1,8}"})
    assert st.serialize_structural_tag(raw) == raw


def test_kill_switch(monkeypatch):
    monkeypatch.setattr(st, "_NORMALIZE", False)
    out = json.loads(st.serialize_structural_tag(_tag()))
    assert out["tags"][0]["content"]["pattern"] == A + "{1,}"
