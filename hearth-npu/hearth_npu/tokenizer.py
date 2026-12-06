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
    """Byte-level BPE tokenizer loaded from `qwen4_tokenizer.json` (extracted from GGUF metadata)."""

    def __init__(self, tokenizer_json: Path | str):
        path = Path(tokenizer_json)
        if not path.is_file():
            raise FileNotFoundError(f"Qwen4 tokenizer file not found: {path}")
        data = json.loads(path.read_text(encoding="utf-8"))
        self.tokens: list[str] = data["tokens"]
        self.token_types: list[int] = data.get("token_type", [])
        self.encoder: dict[str, int] = {tok: i for i, tok in enumerate(self.tokens)}
        self.decoder: list[str] = self.tokens
        self.eos_token_id: int = int(data.get("eos_token_id", 248046))
        self.pad_token_id: int = int(data.get("pad_token_id", 248044))
        self.im_start_id: int = self.encoder.get("<|im_start|>", 248045)
        self.im_end_id: int = self.encoder.get("<|im_end|>", 248046)
        self.eot_id: int = self.encoder.get("<|endoftext|>", 248044)
        self.stop_token_ids: set[int] = {self.eos_token_id, self.im_end_id, self.eot_id}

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

    def decode(self, token_ids: list[int], *, skip_special: bool = True) -> str:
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
                if not skip_special:
                    flush_bytes()
                    parts.append(self.decoder[tid])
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

    def format_chat(self, messages: list[dict[str, Any]], *, enable_thinking: bool = False) -> list[int]:
        """Render OpenAI messages using Qwen4's `<|im_start|>role\\n...<|im_end|>\\n` chat format."""
        ids: list[int] = []
        for msg in messages:
            role = str(msg.get("role") or "user").strip()
            raw_content = msg.get("content")
            if isinstance(raw_content, list):
                content = "".join(
                    str(item.get("text", "")) if isinstance(item, dict) else str(item)
                    for item in raw_content
                )
            else:
                content = str(raw_content or "")
            ids.append(self.im_start_id)
            ids.extend(self.encode(f"{role}\n", allow_special=False))
            ids.extend(self.encode(content, allow_special=False))
            ids.append(self.im_end_id)
            ids.extend(self.encode("\n", allow_special=False))

        # Assistant generation prompt
        ids.append(self.im_start_id)
        ids.extend(self.encode("assistant\n", allow_special=False))
        if enable_thinking:
            ids.extend(self.encode("<think>\n", allow_special=True))
        else:
            ids.extend(self.encode("<think></think>", allow_special=True))
        return ids
