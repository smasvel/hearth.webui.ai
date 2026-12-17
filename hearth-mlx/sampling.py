"""Per-request decoding controls."""

import math
from collections import Counter

import numpy as np


class Sampler:
    def __init__(self, body, ids):
        self.temp = float(body.get("temperature") or 0)
        self.k = int(body.get("top_k", 20))
        self.p = float(body.get("top_p", 0.95))
        self.repeat = float(
            body.get("repetition_penalty", body.get("repeat_penalty", 1))
        )
        self.freq = float(body.get("frequency_penalty", 0))
        self.presence = float(body.get("presence_penalty", 0))
        if (
            not all(
                map(
                    math.isfinite,
                    (self.temp, self.p, self.repeat, self.freq, self.presence),
                )
            )
            or self.temp < 0
            or self.k < 0
            or not 0 < self.p <= 1
            or self.repeat <= 0
        ):
            raise ValueError("Invalid sampling controls")
        self.rng = np.random.default_rng(body.get("seed"))
        self.seen = Counter(ids)
        self.penalize = self.repeat != 1 or self.freq != 0 or self.presence != 0

    def choose(self, scores):
        if self.penalize:
            idx = list(self.seen)
            selected = scores[idx]
            scores[idx] = (
                np.where(selected > 0, selected / self.repeat, selected * self.repeat)
                - self.freq * np.array(list(self.seen.values()))
                - self.presence
            )
        if not self.temp:
            return int(np.argmax(scores))
        k = min(self.k or len(scores), len(scores))
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top])]
        prob = np.exp((scores[top].astype(float) - scores[top[0]]) / self.temp)
        prob /= prob.sum()
        prob[np.cumsum(prob) - prob >= self.p] = 0
        return int(self.rng.choice(top, p=prob / prob.sum()))
