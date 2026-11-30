# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import os
import re
from typing import Any

from dynamo.llm.exceptions import InvalidArgument

VLLM_STRUCTURED_OUTPUT_BACKEND = "vllm_structured_output_backend"
VLLM_STRUCTURAL_TAG_FORMAT_SUPPORTED = "vllm_structural_tag_format_supported"
TOOL_CALL_STRUCTURAL_TAG_EXCLUDES_REASONING_RUNTIME_KEY = (
    "tool_call_structural_tag_excludes_reasoning"
)

# HOTFIX (rainhollow 2026-11-18): xgrammar <= 0.2.9 masks `X{n,}` ~5,000x slower than the equivalent `X...X+`
# (~59 ms vs ~0.009 ms per token, vocab 163,840); vLLM fills masks serially in EngineCore, so decode steps stall.
# Rewrite open-ended counted repetitions in structural-tag regexes to equivalent `+`/`*` forms before backends
# compile them. Kill switch: DYN_STRUCTURAL_TAG_REGEX_NORMALIZE=0.
_NORMALIZE = os.environ.get("DYN_STRUCTURAL_TAG_REGEX_NORMALIZE", "1") != "0"


MAX_EXPAND = 64
_OPEN_REP = re.compile(r"\{(\d+),\}")


def _atom_start(p: str, end: int) -> int:
    """Index where the atom ending at p[end-1] starts, or -1 if it cannot be determined."""
    if end <= 0:
        return -1
    c = p[end - 1]
    if c == ")":
        depth = 0; i = end - 1
        while i >= 0:
            ch = p[i]
            # skip escaped chars and character classes when scanning left
            if i > 0 and p[i - 1] == "\\" and not (i > 1 and p[i - 2] == "\\"):
                i -= 2; continue
            if ch == "]":
                j = i - 1
                while j >= 0 and not (p[j] == "[" and (j == 0 or p[j - 1] != "\\")):
                    j -= 1
                i = j - 1; continue
            if ch == ")":
                depth += 1
            elif ch == "(":
                depth -= 1
                if depth == 0:
                    return i
            i -= 1
        return -1
    if c == "]":
        j = end - 2
        while j >= 0:
            if p[j] == "[" and (j == 0 or p[j - 1] != "\\"):
                # a class like []abc] or [^]abc] is not produced by the builders; good enough
                return j
            j -= 1
        return -1
    if end >= 2 and p[end - 2] == "\\":
        return end - 2
    if c in "*+?}|(":
        return -1  # quantifier on a quantifier / not an atom: leave unchanged
    return end - 1


def normalize_pattern(p: str) -> tuple[str, int]:
    """Return (rewritten pattern, number of rewrites)."""
    out = p; n = 0; pos = 0
    while True:
        m = _OPEN_REP.search(out, pos)
        if not m:
            break
        # skip quantifier-looking text that is escaped (e.g. \{1,})
        if m.start() > 0 and out[m.start() - 1] == "\\":
            pos = m.end(); continue
        start = _atom_start(out, m.start())
        k = int(m.group(1))
        if start < 0 or k > MAX_EXPAND:
            pos = m.end(); continue
        atom = out[start:m.start()]
        if k == 0:
            rep = atom + "*"
        elif k == 1:
            rep = atom + "+"
        else:
            rep = atom * (k - 1) + atom + "+"
        out = out[:start] + rep + out[m.end():]
        pos = start + len(rep); n += 1
    return out, n


def normalize_structural_tag(obj: Any) -> tuple[Any, int]:
    """Rewrite regex patterns in a structural-tag dict (in place on a copy-free walk). Returns (obj, rewrites)."""
    total = 0
    if isinstance(obj, dict):
        if obj.get("type") == "regex" and isinstance(obj.get("pattern"), str):
            obj["pattern"], c = normalize_pattern(obj["pattern"]); total += c
        for v in obj.values():
            if isinstance(v, (dict, list)):
                _, c = normalize_structural_tag(v); total += c
    elif isinstance(obj, list):
        for v in obj:
            _, c = normalize_structural_tag(v); total += c
    return obj, total


def serialize_structural_tag(structural_tag: Any) -> str | None:
    """Return structural tag as the JSON string expected by backends."""
    if structural_tag is None:
        return None
    if hasattr(structural_tag, "model_dump"):
        structural_tag = structural_tag.model_dump()
    if _NORMALIZE:
        if isinstance(structural_tag, str):
            if "{" in structural_tag and ",}" in structural_tag:
                obj, n = normalize_structural_tag(json.loads(structural_tag))
                if n:
                    return json.dumps(obj)
        elif isinstance(structural_tag, (dict, list)):
            structural_tag, _ = normalize_structural_tag(structural_tag)
    return (
        structural_tag
        if isinstance(structural_tag, str)
        else json.dumps(structural_tag)
    )


def validate_structural_tag_backend(
    structural_tag: str,
    backend: str,
    *,
    backend_label: str,
    supported_backends: tuple[str, ...],
    legacy_backend: str,
) -> None:
    """Reject unsupported tags before handing them to the selected engine."""
    if backend in supported_backends or (
        backend == legacy_backend and _accepts_legacy_tag(structural_tag)
    ):
        return

    supported = " or ".join(repr(name) for name in supported_backends)
    raise InvalidArgument(
        f"{backend_label} {backend!r} does not support this structural tag. "
        f"Configure the worker to use {supported}."
    )


def _accepts_legacy_tag(tag: Any) -> bool:
    if isinstance(tag, str):
        try:
            tag = json.loads(tag)
        except json.JSONDecodeError:
            # Leave malformed grammar syntax to the engine.
            return True
    return (
        isinstance(tag, dict)
        and tag.get("triggers") is not None
        and tag.get("structures") is not None
    )


def supports_structural_tag_format(backend: str | None) -> bool | None:
    """Support for the modern format tag in the supported vLLM release."""
    if backend in ("auto", "xgrammar"):
        return True
    if backend in ("guidance", "outlines", "lm-format-enforcer"):
        return False
    return None


def structural_tag_backend_compatible(tag: Any, backend: str | None) -> bool:
    return supports_structural_tag_format(backend) is True or (
        backend == "guidance" and _accepts_legacy_tag(tag)
    )


def structural_tag_backend_error(backend: str | None) -> str:
    return (
        f"vLLM structured-output backend {backend!r} does not support this "
        "structural tag, or its support is unknown. This request needs a tag "
        "to enforce the output format and reasoning boundary. Configure the "
        "worker to use 'auto' or 'xgrammar'."
    )


def publish_vllm_structural_tag_backend(runtime_config: Any, vllm_config: Any) -> None:
    backend = vllm_config.structured_outputs_config.backend
    runtime_config.set_engine_specific(
        VLLM_STRUCTURED_OUTPUT_BACKEND, json.dumps(backend)
    )
    runtime_config.set_engine_specific(
        VLLM_STRUCTURAL_TAG_FORMAT_SUPPORTED,
        json.dumps(supports_structural_tag_format(backend)),
    )


def publish_vllm_structural_tag_reasoning_policy(
    runtime_config: Any, vllm_config: Any
) -> None:
    """Publish whether the vLLM engine holds grammar back until reasoning ends."""
    config = vllm_config.structured_outputs_config
    runtime_config.set_engine_specific(
        TOOL_CALL_STRUCTURAL_TAG_EXCLUDES_REASONING_RUNTIME_KEY,
        json.dumps(bool(config.reasoning_parser) and not config.enable_in_reasoning),
    )
