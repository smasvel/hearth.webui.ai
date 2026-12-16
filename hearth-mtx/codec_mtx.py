"""GGUF vocabulary, scored SentencePiece merges and byte-level BPE."""

import itertools
import re


class Codec:
    def __init__(self, meta):
        self.tokens = meta["tokenizer.ggml.tokens"]
        self.ids = {piece: i for i, piece in enumerate(self.tokens)}
        self.eos = meta["tokenizer.ggml.eos_token_id"]
        self.bos = meta.get("tokenizer.ggml.bos_token_id")
        self.bytelevel = meta["tokenizer.ggml.model"] == "gpt2"
        if not meta.get("tokenizer.ggml.add_bos_token", not self.bytelevel):
            self.bos = None
        if self.bytelevel:
            from tokenizers import Regex, pre_tokenizers

            self.ranks = {
                tuple(pair.split(" ", 1)): i
                for i, pair in enumerate(meta["tokenizer.ggml.merges"])
            }
            direct = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
            extra = iter(range(256, 512))
            self.enc = [chr(i if i in direct else next(extra)) for i in range(256)]
            self.dec = {c: i for i, c in enumerate(self.enc)}
            self.special = {
                s for s in self.tokens if s.startswith("<|") and s.endswith("|>")
            }
            self.special.update(
                s
                for s, t in zip(self.tokens, meta.get("tokenizer.ggml.token_type", []))
                if t in (3, 4) and s.startswith("<") and s.endswith(">")
            )
            self.boundary = (
                re.compile("(" + "|".join(map(re.escape, self.special)) + ")")
                if self.special
                else None
            )
            pattern = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
            self.split = pre_tokenizers.Split(Regex(pattern), "isolated")
        elif meta["tokenizer.ggml.model"] == "llama":
            self.scores = meta["tokenizer.ggml.scores"]
        else:
            raise ValueError("Unsupported tokenizer")

    def merge(self, parts):
        while len(parts) > 1:
            best = None
            for i, (a, b) in enumerate(itertools.pairwise(parts)):
                if self.bytelevel:
                    rank = self.ranks.get((a, b))
                else:
                    idx = self.ids.get(a + b)
                    rank = -self.scores[idx] if idx is not None else None
                if rank is not None and (best is None or rank < best[0]):
                    best = rank, i
            if best is None:
                break
            i = best[1]
            parts[i : i + 2] = [parts[i] + parts[i + 1]]
        return [self.ids[p] for p in parts]

    def encode(self, text):
        ids = [] if self.bos is None else [self.bos]
        if self.bytelevel:
            for part in self.boundary.split(text) if self.boundary else [text]:
                if part in self.special:
                    ids.append(self.ids[part])
                    continue
                for word, _ in self.split.pre_tokenize_str(part):
                    ids.extend(self.merge([self.enc[b] for b in word.encode()]))
        else:
            parts = []
            for c in (" " + text).replace(" ", "▁"):
                if c in self.ids:
                    parts.append(c)
                else:
                    parts.extend(f"<0x{b:02X}>" for b in c.encode())
            ids.extend(self.merge(parts))
        return ids

    def piece(self, token):
        s = self.tokens[token]
        if self.bytelevel:
            return s.encode() if s in self.special else bytes(self.dec[c] for c in s)
        if re.fullmatch(r"<0x[0-9A-F]{2}>", s):
            return bytes([int(s[3:5], 16)])
        return s.replace("▁", " ").encode()
