"""Zero-dependency GPT-2 Byte-Level BPE tokenizer & chat template renderer for Qwen4-35B-A3B."""
from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any


def _bytes_to_unicode() -> dict[int, str]:
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


_BYTE_ENCODER = _bytes_to_unicode()
_BYTE_DECODER = {v: k for k, v in _BYTE_ENCODER.items()}

# Qwen / GPT-4 style pre-tokenization pattern (Python standard `re` compatible).
_PRETOK_RE = re.compile(
    r"""(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\nA-Za-z0-9]?[A-Za-z]+|[0-9]| ?[^\sA-Za-z0-9]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"""
)


class Qwen4Tokenizer:
    """Byte-level BPE tokenizer loaded from `tokenizer.json` or directly from GGUF metadata dict."""

    def __init__(self, tokenizer_json: Path | str | dict[str, Any]):
        if isinstance(tokenizer_json, dict):
            data = tokenizer_json
        else:
            path = Path(tokenizer_json)
            if not path.is_file():
                raise FileNotFoundError(f"Qwen4 tokenizer file not found: {path}")
            data = json.loads(path.read_text(encoding="utf-8"))
        self.tokens: list[str] = data["tokens"]
        self.token_types: list[int] = data.get("token_type", [])
        self.encoder: dict[str, int] = {tok: i for i, tok in enumerate(self.tokens)}
        self.decoder: list[str] = self.tokens
        self.eos_token_id: int = int(data["eos_token_id"]) if data.get("eos_token_id") is not None else 248046
        self.bos_token_id: int | None = int(data["bos_token_id"]) if data.get("bos_token_id") is not None else None
        self.pad_token_id: int = int(data["pad_token_id"]) if data.get("pad_token_id") is not None else self.eos_token_id
        self.im_start_id: int | None = self.encoder.get("<|im_start|>")
        self.im_end_id: int | None = self.encoder.get("<|im_end|>")
        self.eot_id: int | None = self.encoder.get("<|endoftext|>")
        self.stop_token_ids: set[int] = {self.eos_token_id}
        for stop_tok in ("<|im_end|>", "<|endoftext|>", "<|eot_id|>", "<end_of_turn>", "</s>", "<|eot|>"):
            sid = self.encoder.get(stop_tok)
            if sid is not None:
                self.stop_token_ids.add(sid)

        # Native HF Jinja chat template (copied from GGUF metadata by the converter).
        # Models whose turn markers are not ChatML (e.g. Muse-Glimmer's
        # <|start|>/<|message|>/<|eot|>) must be rendered with their own template.
        ct = data.get("chat_template") or ""
        if isinstance(ct, list):
            ct = next((e.get("template", "") for e in ct if isinstance(e, dict) and e.get("template")), "")
        self.chat_template: str = ct if isinstance(ct, str) else ""

        self.bpe_ranks: dict[tuple[str, str], int] = {}
        for rank, merge in enumerate(data.get("merges", [])):
            parts = merge.split(" ")
            if len(parts) == 2:
                self.bpe_ranks[(parts[0], parts[1])] = rank

        self.special_tokens: dict[str, int] = {}
        for idx, ttype in enumerate(self.token_types):
            if ttype in (3, 4):
                self.special_tokens[self.tokens[idx]] = idx
        if self.special_tokens:
            ordered = sorted(self.special_tokens.keys(), key=len, reverse=True)
            self._special_re: re.Pattern[str] | None = re.compile("|".join(re.escape(s) for s in ordered))
        else:
            self._special_re = None

        self._bpe_cache: dict[str, tuple[str, ...]] = {}

    def _bpe(self, token: str) -> tuple[str, ...]:
        cached = self._bpe_cache.get(token)
        if cached is not None:
            return cached
        word = tuple(token)
        if len(word) <= 1:
            self._bpe_cache[token] = word
            return word
        while len(word) > 1:
            best_pair: tuple[str, str] | None = None
            best_rank = 1_000_000_000
            for i in range(len(word) - 1):
                pair = (word[i], word[i + 1])
                r = self.bpe_ranks.get(pair)
                if r is not None and r < best_rank:
                    best_rank = r
                    best_pair = pair
            if best_pair is None:
                break
            first, second = best_pair
            new_word: list[str] = []
            i = 0
            while i < len(word):
                if i < len(word) - 1 and word[i] == first and word[i + 1] == second:
                    new_word.append(first + second)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = tuple(new_word)
        self._bpe_cache[token] = word
        return word

    def _encode_ordinary(self, text: str) -> list[int]:
        ids: list[int] = []
        for match in _PRETOK_RE.finditer(text):
            piece = match.group(0)
            bpe_in = "".join(_BYTE_ENCODER[b] for b in piece.encode("utf-8"))
            for tok in self._bpe(bpe_in):
                tid = self.encoder.get(tok)
                if tid is not None:
                    ids.append(tid)
                else:
                    for ch in tok:
                        cid = self.encoder.get(ch)
                        if cid is not None:
                            ids.append(cid)
        return ids

    def encode(self, text: str, *, allow_special: bool = True) -> list[int]:
        if not text:
            return []
        if not allow_special or self._special_re is None:
            return self._encode_ordinary(text)
        ids: list[int] = []
        pos = 0
        for m in self._special_re.finditer(text):
            if m.start() > pos:
                ids.extend(self._encode_ordinary(text[pos:m.start()]))
            ids.append(self.special_tokens[m.group(0)])
            pos = m.end()
        if pos < len(text):
            ids.extend(self._encode_ordinary(text[pos:]))
        return ids

    def decode(
        self,
        token_ids: list[int],
        *,
        skip_special: bool = True,
        keep_special: set[str] | frozenset[str] | None = None,
    ) -> str:
        byte_buf = bytearray()
        parts: list[str] = []

        def flush_bytes() -> None:
            if byte_buf:
                parts.append(byte_buf.decode("utf-8", errors="replace"))
                byte_buf.clear()

        for tid in token_ids:
            if tid < 0 or tid >= len(self.decoder):
                continue
            if tid < len(self.token_types) and self.token_types[tid] in (3, 4):
                tok_str = self.decoder[tid]
                if not skip_special or (keep_special and tok_str in keep_special):
                    flush_bytes()
                    parts.append(tok_str)
                continue
            tok = self.decoder[tid]
            for ch in tok:
                b = _BYTE_DECODER.get(ch)
                if b is not None:
                    byte_buf.append(b)
                else:
                    flush_bytes()
                    parts.append(ch)
        flush_bytes()
        return "".join(parts)

    @staticmethod
    def _render_tools_block(tools: list[dict[str, Any]], tool_choice: Any = None) -> str:
        lines = [
            "# Tools",
            "",
            "You may call one or more functions to assist with the user query.",
            "",
            "You are provided with function signatures within <tools></tools> XML tags:",
            "<tools>",
        ]
        for tool in tools:
            if not isinstance(tool, dict):
                continue
            if tool.get("type") == "function" and "function" in tool:
                spec = tool
            elif "function" in tool:
                spec = {"type": "function", "function": tool["function"]}
            else:
                spec = {"type": "function", "function": tool}
            lines.append(json.dumps(spec, ensure_ascii=False, separators=(",", ":")))
        lines.extend([
            "</tools>",
            "",
            "If you choose to call a function, use exactly this format:",
            "<tool_call>",
            "<function={function-name}>",
            "<parameter={parameter-name}>",
            "{parameter-value}",
            "</parameter>",
            "</function>",
            "</tool_call>",
        ])
        if tool_choice == "required":
            lines.append("\nYou MUST call at least one of the provided functions to answer this turn.")
        elif isinstance(tool_choice, dict) and tool_choice.get("type") == "function":
            fn_name = (tool_choice.get("function") or {}).get("name")
            if isinstance(fn_name, str) and fn_name.strip():
                lines.append(f"\nYou MUST call the `{fn_name.strip()}` function for this turn.")
        return "\n".join(lines)

    def _encode_tool_calls_xml(self, tool_calls: list[dict[str, Any]]) -> list[int]:
        """Encode assistant tool_calls using Qwen4's native `<tool_call>` special token markers."""
        ids: list[int] = []
        tc_open = self.encoder.get("<tool_call>")
        tc_close = self.encoder.get("</tool_call>")
        for call in tool_calls:
            if not isinstance(call, dict):
                continue
            fn = call.get("function") if isinstance(call.get("function"), dict) else call
            name = str(fn.get("name") or "").strip()
            if not name:
                continue
            raw_args = fn.get("arguments")
            if isinstance(raw_args, str):
                try:
                    parsed = json.loads(raw_args) if raw_args.strip() else {}
                    args = parsed if isinstance(parsed, dict) else {}
                except ValueError:
                    args = {}
            elif isinstance(raw_args, dict):
                args = raw_args
            else:
                args = {}
            if tc_open is not None:
                ids.append(tc_open)
            else:
                ids.extend(self.encode("<tool_call>", allow_special=False))
            ids.extend(self.encode(f"\n<function={name}>\n", allow_special=False))
            for arg_name, arg_val in args.items():
                val_str = arg_val if isinstance(arg_val, str) else json.dumps(arg_val, ensure_ascii=False)
                ids.extend(self.encode(f"<parameter={arg_name}>\n{val_str}\n</parameter>\n", allow_special=False))
            ids.extend(self.encode("</function>\n", allow_special=False))
            if tc_close is not None:
                ids.append(tc_close)
            else:
                ids.extend(self.encode("</tool_call>", allow_special=False))
        return ids

    def _encode_tools_block(self, tools: list[dict[str, Any]], tool_choice: Any = None) -> list[int]:
        """Encode the `# Tools` system block using native `<tool_call>`/`</tool_call>` control tokens."""
        prefix_lines = [
            "# Tools",
            "",
            "You may call one or more functions to assist with the user query.",
            "",
            "You are provided with function signatures within <tools></tools> XML tags:",
            "<tools>",
        ]
        for tool in tools:
            if not isinstance(tool, dict):
                continue
            if tool.get("type") == "function" and "function" in tool:
                spec = tool
            elif "function" in tool:
                spec = {"type": "function", "function": tool["function"]}
            else:
                spec = {"type": "function", "function": tool}
            prefix_lines.append(json.dumps(spec, ensure_ascii=False))
        prefix_lines.extend([
            "</tools>",
            "",
            "If you choose to call a function, use exactly this format:",
            "",
        ])
        ids = self.encode("\n".join(prefix_lines), allow_special=False)
        tc_open = self.encoder.get("<tool_call>")
        tc_close = self.encoder.get("</tool_call>")
        if tc_open is not None:
            ids.append(tc_open)
        else:
            ids.extend(self.encode("<tool_call>", allow_special=False))
        ids.extend(
            self.encode(
                "\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n",
                allow_special=False,
            )
        )
        if tc_close is not None:
            ids.append(tc_close)
        else:
            ids.extend(self.encode("</tool_call>", allow_special=False))
        if tool_choice == "required":
            ids.extend(
                self.encode(
                    "\n\nYou MUST call at least one of the provided functions to answer this turn.",
                    allow_special=False,
                )
            )
        elif isinstance(tool_choice, dict) and tool_choice.get("type") == "function":
            fn_name = (tool_choice.get("function") or {}).get("name")
            if isinstance(fn_name, str) and fn_name.strip():
                ids.extend(
                    self.encode(
                        f"\n\nYou MUST call the `{fn_name.strip()}` function for this turn.",
                        allow_special=False,
                    )
                )
        return ids

    def render_native_chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any = None,
        enable_thinking: bool = False,
        add_generation_prompt: bool = True,
    ) -> list[int] | None:
        """Render the model's own Jinja chat template and tokenize the result.

        Returns None when no native template is stored. Tool-call arguments are
        normalized from JSON strings to dicts, as HF chat templates expect.
        """
        if not self.chat_template:
            return None
        import jinja2
        from jinja2.sandbox import SandboxedEnvironment
        from datetime import datetime

        def _raise(msg: str):
            raise ValueError(msg)

        env = SandboxedEnvironment(undefined=jinja2.ChainableUndefined)
        env.globals["raise_exception"] = _raise
        env.globals["strftime_now"] = lambda fmt: datetime.now().strftime(fmt)
        # HF chat templates (e.g. Inkling-2) pass `sort_keys=` / `ensure_ascii=` to `| tojson`,
        # which Jinja2's built-in `do_tojson` does not accept.
        env.filters["tojson"] = lambda val, **kw: json.dumps(
            val, ensure_ascii=kw.pop("ensure_ascii", False), **kw
        )
        norm: list[dict[str, Any]] = []
        for msg in messages:
            m = dict(msg)
            if isinstance(m.get("tool_calls"), list):
                tcs = []
                for tc in m["tool_calls"]:
                    tc = dict(tc)
                    fn = dict(tc.get("function") or {})
                    if isinstance(fn.get("arguments"), str):
                        try:
                            fn["arguments"] = json.loads(fn["arguments"])
                        except ValueError:
                            pass
                    tc["function"] = fn
                    tcs.append(tc)
                m["tool_calls"] = tcs
            norm.append(m)
        bos = self.decoder[self.bos_token_id] if self.bos_token_id is not None else ""
        eos = self.decoder[self.eos_token_id] if self.eos_token_id is not None else ""
        # Strip HF training-only `{% generation %}` / `{% endgeneration %}` tags (no-op at inference).
        cleaned_template = re.sub(r"\{%-?\s*(?:end)?generation\s*-?%\}", "", self.chat_template)
        text = env.from_string(cleaned_template).render(
            messages=norm,
            tools=tools,
            tool_choice=tool_choice,
            enable_thinking=enable_thinking,
            reasoning_strength="high" if enable_thinking else "low",
            add_generation_prompt=add_generation_prompt,
            bos_token=bos,
            eos_token=eos,
            pad_token="",
            date_string=datetime.now().strftime("%d %b %Y"),
        )
        # Muse-Glimmer turns end with `<|start|>assistant` and expect ` to=self<|message|>`
        # (internal thinking) or ` to=user<|message|>` (direct reply). When thinking is off
        # and no tools are active, prefill ` to=user<|message|>` to answer directly.
        if (
            add_generation_prompt
            and not enable_thinking
            and not tools
            and text.endswith("<|start|>assistant")
            and "<|message|>" in self.encoder
        ):
            text = text + " to=user<|message|>"
        return self.encode(text, allow_special=True)

    def format_chat(
        self,
        messages: list[dict[str, Any]],
        *,
        enable_thinking: bool = False,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any = None,
    ) -> list[int]:
        """Render OpenAI messages (including tools, tool_calls, and tool results) using the model's native chat markers."""
        def _content(msg: dict[str, Any]) -> str:
            raw_content = msg.get("content")
            if isinstance(raw_content, list):
                return "".join(
                    str(item.get("text", "")) if isinstance(item, dict) else str(item)
                    for item in raw_content
                )
            return str(raw_content or "")

        active_tools = tools if (tools and tool_choice != "none") else None
        tools_block = self._render_tools_block(active_tools, tool_choice=tool_choice) if active_tools else ""

        if self.im_start_id is not None and self.im_end_id is not None:
            ids: list[int] = []
            has_qwen4_tool_tokens = "<tool_call>" in self.encoder and "</tool_call>" in self.encoder
            has_think_tokens = "<think>" in self.encoder and "</think>" in self.encoder

            if has_qwen4_tool_tokens and has_think_tokens:
                # Match Qwen4's native `chat_template.jinja` preamble so tool calling works out of the box.
                effort = "high" if enable_thinking else "off"
                ids.append(self.im_start_id)
                ids.extend(self.encode(f"system\nReasoning effort is set to {effort}.", allow_special=False))
                if active_tools:
                    ids.extend(self.encode("\n\n", allow_special=False))
                    ids.extend(self._encode_tools_block(active_tools, tool_choice=tool_choice))
                ids.append(self.im_end_id)
                ids.extend(self.encode("\n", allow_special=False))
            elif active_tools:
                ids.append(self.im_start_id)
                ids.extend(self.encode("system\n", allow_special=False))
                ids.extend(self._encode_tools_block(active_tools, tool_choice=tool_choice))
                ids.append(self.im_end_id)
                ids.extend(self.encode("\n", allow_special=False))

            for msg in messages:
                role = str(msg.get("role") or "user").strip()
                if role == "developer":
                    role = "system"
                ids.append(self.im_start_id)
                if role == "assistant":
                    ids.extend(self.encode("assistant\n", allow_special=False))
                    if has_think_tokens:
                        reasoning = str(msg.get("reasoning_content") or msg.get("reasoning") or "").strip()
                        ids.append(self.encoder["<think>"])
                        if reasoning:
                            ids.extend(self.encode(reasoning, allow_special=False))
                        ids.append(self.encoder["</think>"])
                    text_body = _content(msg).strip()
                    if text_body:
                        ids.extend(self.encode(text_body, allow_special=False))
                    tcalls = msg.get("tool_calls")
                    if isinstance(tcalls, list) and tcalls:
                        ids.extend(self._encode_tool_calls_xml(tcalls))
                    ids.append(self.im_end_id)
                    ids.extend(self.encode("\n", allow_special=False))
                elif role == "tool":
                    ids.extend(self.encode("tool\n", allow_special=False))
                    ids.extend(self.encode(_content(msg) + "\n", allow_special=False))
                    ids.append(self.im_end_id)
                    ids.extend(self.encode("\n", allow_special=False))
                else:
                    ids.extend(self.encode(f"{role}\n", allow_special=False))
                    ids.extend(self.encode(_content(msg), allow_special=False))
                    ids.append(self.im_end_id)
                    ids.extend(self.encode("\n", allow_special=False))

            ids.append(self.im_start_id)
            ids.extend(self.encode("assistant\n", allow_special=False))
            if has_think_tokens:
                ids.append(self.encoder["<think>"])
                if not enable_thinking:
                    ids.append(self.encoder["</think>"])
            return ids

        if "<|start_header_id|>" in self.encoder and "<|eot_id|>" in self.encoder:
            ids = [self.bos_token_id] if self.bos_token_id is not None else []
            sh = self.encoder["<|start_header_id|>"]
            eh = self.encoder["<|end_header_id|>"]
            eot = self.encoder["<|eot_id|>"]
            if tools_block:
                ids.extend([sh, *self.encode("system", allow_special=False), eh])
                ids.extend(self.encode("\n\n" + tools_block, allow_special=False))
                ids.append(eot)
            for msg in messages:
                role = str(msg.get("role") or "user").strip()
                ids.extend([sh, *self.encode(role, allow_special=False), eh])
                ids.extend(self.encode("\n\n" + _content(msg), allow_special=False))
                if role == "assistant" and isinstance(msg.get("tool_calls"), list) and msg["tool_calls"]:
                    ids.extend(self._encode_tool_calls_xml(msg["tool_calls"]))
                ids.append(eot)
            ids.extend([sh, *self.encode("assistant", allow_special=False), eh, *self.encode("\n\n", allow_special=False)])
            return ids

        if "<start_of_turn>" in self.encoder and "<end_of_turn>" in self.encoder:
            ids = [self.bos_token_id] if self.bos_token_id is not None else []
            st = self.encoder["<start_of_turn>"]
            et = self.encoder["<end_of_turn>"]
            if tools_block:
                ids.extend([st, *self.encode(f"user\n{tools_block}", allow_special=False), et, *self.encode("\n", allow_special=False)])
            for msg in messages:
                role = "model" if str(msg.get("role") or "").strip() == "assistant" else "user"
                ids.extend([st, *self.encode(f"{role}\n{_content(msg)}", allow_special=False), et, *self.encode("\n", allow_special=False)])
            ids.extend([st, *self.encode("model\n", allow_special=False)])
            return ids

        ids = [self.bos_token_id] if self.bos_token_id is not None else []
        if tools_block:
            ids.extend(self.encode(f"system: {tools_block}\n\n", allow_special=False))
        for msg in messages:
            role = str(msg.get("role") or "user").strip()
            ids.extend(self.encode(f"{role}: {_content(msg)}\n\n", allow_special=False))
        ids.extend(self.encode("assistant: ", allow_special=False))
        return ids
