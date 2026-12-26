"""Native Qwen4 / Qwen3 / ChatML tool-call and reasoning parser for Hearth-NPU.

Supports both:
  1. Qwen4 / Qwen3.5 XML tool format:
       <tool_call>
       <function=read>
       <parameter=filePath>
       README.md
       </parameter>
       </function>
       </tool_call>
  2. JSON inside <tool_call> tags:
       <tool_call>
       {"name": "read", "arguments": {"filePath": "README.md"}}
       </tool_call>
  3. Incremental streaming via `StreamingToolCallParser`, which forwards ordinary
     assistant text and `<think>...</think>` reasoning immediately while holding back
     `<tool_call>...</tool_call>` markup and emitting structured OpenAI `tool_calls`
     deltas as each call completes.
"""
from __future__ import annotations

import ast
import json
import re
from typing import Any
import uuid

_TOOL_BLOCK_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
_FUNCTION_RE = re.compile(r"<function\s*=\s*([^\s>]+)\s*>(.*?)</function>", re.DOTALL)
_PARAMETER_RE = re.compile(r"<parameter\s*=\s*([^>\n]+?)\s*>(.*?)</parameter>", re.DOTALL)
_OPEN_FUNCTION_RE = re.compile(r"<function\s*=\s*([^\s>]+)\s*>(.*)", re.DOTALL)


def tool_schemas_by_name(tools: list[dict[str, Any]] | None) -> dict[str, dict[str, Any]]:
    schemas: dict[str, dict[str, Any]] = {}
    for tool in tools or []:
        if not isinstance(tool, dict):
            continue
        fn = tool.get("function") if isinstance(tool.get("function"), dict) else tool
        name = fn.get("name")
        if isinstance(name, str) and name.strip():
            params = fn.get("parameters")
            schemas[name.strip()] = params if isinstance(params, dict) else {}
    return schemas


def _coerce_param_value(raw: str, prop_schema: dict[str, Any] | None) -> Any:
    """Coerce an XML parameter string according to the offered JSON Schema property type."""
    if not isinstance(raw, str):
        return raw
    # Strip exactly one leading/trailing newline introduced by the Qwen4 XML layout
    # (`<parameter=k>\nvalue\n</parameter>`) while preserving intentional indentation.
    val = raw
    if val.startswith("\r\n"):
        val = val[2:]
    elif val.startswith("\n"):
        val = val[1:]
    if val.endswith("\r\n"):
        val = val[:-2]
    elif val.endswith("\n"):
        val = val[:-1]

    if not isinstance(prop_schema, dict):
        return val
    expected = prop_schema.get("type")
    if isinstance(expected, list):
        expected = next((t for t in expected if t != "null"), None)
    stripped = val.strip()
    if expected == "string":
        return val
    if expected == "integer":
        try:
            return int(stripped)
        except ValueError:
            try:
                f = float(stripped)
                return int(f) if f.is_integer() else val
            except ValueError:
                return val
    if expected == "number":
        try:
            f = float(stripped)
            if f.is_integer() and "." not in stripped and "e" not in stripped.lower():
                return int(f)
            return f
        except ValueError:
            return val
    if expected == "boolean":
        low = stripped.lower()
        if low == "true":
            return True
        if low == "false":
            return False
        return val
    if expected in ("array", "object"):
        for loader in (json.loads, ast.literal_eval):
            try:
                parsed = loader(stripped)
                if (expected == "array" and isinstance(parsed, list)) or (
                    expected == "object" and isinstance(parsed, dict)
                ):
                    return parsed
            except (ValueError, SyntaxError):
                pass
        return val
    return val


def _restore_schema_types(arguments: dict[str, Any], schema: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(arguments, dict):
        return {}
    props = (schema or {}).get("properties")
    if not isinstance(props, dict):
        return arguments
    out: dict[str, Any] = {}
    for key, val in arguments.items():
        pschema = props.get(key) if isinstance(props.get(key), dict) else None
        if isinstance(val, str) and pschema is not None:
            out[key] = _coerce_param_value(val, pschema)
        else:
            out[key] = val
    return out


def parse_single_tool_block(
    payload: str,
    schemas: dict[str, dict[str, Any]],
) -> list[tuple[str, dict[str, Any]]]:
    """Parse the inner text of one `<tool_call>...</tool_call>` block."""
    text = (payload or "").strip()
    if not text:
        return []
    allowed = set(schemas.keys())

    # 1. Try JSON payload: {"name": ..., "arguments": ...} or list of call objects
    if text.startswith("{") or text.startswith("["):
        try:
            parsed = json.loads(text)
        except ValueError:
            parsed = None
        items = parsed if isinstance(parsed, list) else ([parsed] if isinstance(parsed, dict) else [])
        specs: list[tuple[str, dict[str, Any]]] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            fn = item.get("function")
            if isinstance(fn, dict):
                name = fn.get("name")
                args = fn.get("arguments")
            else:
                name = item.get("name") or (fn if isinstance(fn, str) else None)
                args = item.get("arguments")
            if not isinstance(name, str) or (allowed and name not in allowed):
                continue
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except ValueError:
                    args = {}
            if not isinstance(args, dict):
                args = {}
            specs.append((name, _restore_schema_types(args, schemas.get(name))))
        if specs:
            return specs

    # 2. Qwen4 / Qwen3.5 XML format: <function=NAME><parameter=K>V</parameter></function>
    specs = []
    fn_matches = list(_FUNCTION_RE.finditer(text))
    if not fn_matches:
        # Handle missing closing </function> tag gracefully
        m = _OPEN_FUNCTION_RE.search(text)
        if m:
            fn_matches = [m]
    for fn_match in fn_matches:
        name = fn_match.group(1).strip().strip("\"'")
        if allowed and name not in allowed:
            continue
        fn_body = fn_match.group(2)
        props = (schemas.get(name) or {}).get("properties")
        props_dict = props if isinstance(props, dict) else {}
        args: dict[str, Any] = {}
        for p_match in _PARAMETER_RE.finditer(fn_body):
            p_name = p_match.group(1).strip().strip("\"'")
            p_raw = p_match.group(2)
            args[p_name] = _coerce_param_value(p_raw, props_dict.get(p_name))
        specs.append((name, args))
    return specs


def make_openai_tool_call(name: str, arguments: dict[str, Any], *, call_id: str | None = None) -> dict[str, Any]:
    return {
        "id": call_id or f"call_{uuid.uuid4().hex[:12]}",
        "type": "function",
        "function": {
            "name": name,
            "arguments": json.dumps(arguments, ensure_ascii=False, separators=(",", ":")),
        },
    }


def extract_tool_calls_and_reasoning(
    text: str,
    tools: list[dict[str, Any]] | None = None,
) -> tuple[str, str, list[dict[str, Any]]]:
    """Parse complete model output into `(content, reasoning, tool_calls)`."""
    raw = text or ""
    reasoning_parts: list[str] = []

    def _collect_think(match: re.Match[str]) -> str:
        inner = match.group(1).strip()
        if inner:
            reasoning_parts.append(inner)
        return ""

    without_think = re.sub(r"<think>(.*?)</think>", _collect_think, raw, flags=re.DOTALL)
    # Handle an unclosed <think> if max_tokens cut off mid-thought
    if "<think>" in without_think and "</think>" not in without_think:
        before, _, thought = without_think.partition("<think>")
        if thought.strip():
            reasoning_parts.append(thought.strip())
        without_think = before

    schemas = tool_schemas_by_name(tools)
    if not schemas:
        return without_think.strip(), "\n".join(reasoning_parts).strip(), []

    calls: list[dict[str, Any]] = []
    spans: list[tuple[int, int]] = []
    for match in _TOOL_BLOCK_RE.finditer(without_think):
        specs = parse_single_tool_block(match.group(1), schemas)
        if specs:
            spans.append(match.span())
            for name, args in specs:
                calls.append(make_openai_tool_call(name, args))

    if not spans:
        return without_think.strip(), "\n".join(reasoning_parts).strip(), []

    clean_parts: list[str] = []
    cursor = 0
    for start, stop in spans:
        clean_parts.append(without_think[cursor:start])
        cursor = stop
    clean_parts.append(without_think[cursor:])
    clean = "".join(clean_parts).strip()
    return clean, "\n".join(reasoning_parts).strip(), calls


def _partial_tag_suffix_len(buf: str, tags: tuple[str, ...]) -> int:
    """Return length of the longest suffix of `buf` that is a proper prefix of any tag in `tags`."""
    best = 0
    for tag in tags:
        max_k = min(len(buf), len(tag) - 1)
        for k in range(max_k, best, -1):
            if buf.endswith(tag[:k]):
                best = k
                break
    return best


class StreamingToolCallParser:
    """Incremental parser emitting `content`, `reasoning`, and `tool_call` events."""

    _OPEN_TAGS = ("<think>", "<tool_call>")

    def __init__(self, tools: list[dict[str, Any]] | None = None, *, start_in_think: bool = False):
        self.schemas = tool_schemas_by_name(tools)
        self.tools_enabled = bool(self.schemas)
        self._state = "think" if start_in_think else "text"
        self._buf = ""
        self._tool_buf = ""
        self.tool_call_count = 0

    def feed(self, piece: str) -> list[dict[str, Any]]:
        if not piece:
            return []
        self._buf += piece
        return self._drain(final=False)

    def finalize(self) -> list[dict[str, Any]]:
        return self._drain(final=True)

    def _drain(self, *, final: bool) -> list[dict[str, Any]]:
        events: list[dict[str, Any]] = []
        while self._buf:
            if self._state == "think":
                end_idx = self._buf.find("</think>")
                if end_idx != -1:
                    chunk = self._buf[:end_idx]
                    if chunk:
                        events.append({"kind": "reasoning", "text": chunk})
                    self._buf = self._buf[end_idx + len("</think>"):]
                    self._state = "text"
                    continue
                if final:
                    if self._buf:
                        events.append({"kind": "reasoning", "text": self._buf})
                        self._buf = ""
                    break
                hold = _partial_tag_suffix_len(self._buf, ("</think>",))
                emit = self._buf[: len(self._buf) - hold] if hold else self._buf
                if emit:
                    events.append({"kind": "reasoning", "text": emit})
                    self._buf = self._buf[len(emit):]
                break

            if self._state == "tool_call":
                end_idx = self._buf.find("</tool_call>")
                if end_idx != -1:
                    self._tool_buf += self._buf[:end_idx]
                    self._buf = self._buf[end_idx + len("</tool_call>"):]
                    specs = parse_single_tool_block(self._tool_buf, self.schemas)
                    if specs:
                        for name, args in specs:
                            call = make_openai_tool_call(name, args)
                            events.append({"kind": "tool_call", "index": self.tool_call_count, "tool_call": call})
                            self.tool_call_count += 1
                    else:
                        # Not a recognized tool call: fall back to emitting raw text
                        events.append({"kind": "content", "text": f"<tool_call>{self._tool_buf}</tool_call>"})
                    self._tool_buf = ""
                    self._state = "text"
                    continue
                if final:
                    self._tool_buf += self._buf
                    self._buf = ""
                    specs = parse_single_tool_block(self._tool_buf, self.schemas)
                    if specs:
                        for name, args in specs:
                            call = make_openai_tool_call(name, args)
                            events.append({"kind": "tool_call", "index": self.tool_call_count, "tool_call": call})
                            self.tool_call_count += 1
                    elif self._tool_buf:
                        events.append({"kind": "content", "text": f"<tool_call>{self._tool_buf}"})
                    self._tool_buf = ""
                    self._state = "text"
                    break
                hold = _partial_tag_suffix_len(self._buf, ("</tool_call>",))
                keep_body = self._buf[: len(self._buf) - hold] if hold else self._buf
                self._tool_buf += keep_body
                self._buf = self._buf[len(keep_body):]
                break

            # self._state == "text"
            think_idx = self._buf.find("<think>")
            tool_idx = self._buf.find("<tool_call>") if self.tools_enabled else -1
            candidates = [(i, tag) for i, tag in ((think_idx, "think"), (tool_idx, "tool_call")) if i != -1]
            if candidates:
                idx, next_state = min(candidates, key=lambda x: x[0])
                if idx > 0:
                    events.append({"kind": "content", "text": self._buf[:idx]})
                tag_len = len("<think>") if next_state == "think" else len("<tool_call>")
                self._buf = self._buf[idx + tag_len:]
                self._state = next_state
                continue

            if final:
                if self._buf:
                    events.append({"kind": "content", "text": self._buf})
                    self._buf = ""
                break

            watch = self._OPEN_TAGS if self.tools_enabled else ("<think>",)
            hold = _partial_tag_suffix_len(self._buf, watch)
            emit = self._buf[: len(self._buf) - hold] if hold else self._buf
            if emit:
                events.append({"kind": "content", "text": emit})
                self._buf = self._buf[len(emit):]
            break

        return events
