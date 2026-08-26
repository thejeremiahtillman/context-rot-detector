"""Pluggable model backends. Real backends (Anthropic/OpenAI) answer from
the actual transcript text; SyntheticDecayModel is a controllable test
double with a known injected accuracy-vs-depth curve, used to verify the
detection pipeline itself without needing API access.
"""

from __future__ import annotations

import os
import random
from abc import ABC, abstractmethod

from .probes import Probe
from .transcript import token_count


class Model(ABC):
    @abstractmethod
    def answer(self, transcript: str, question: str) -> str: ...


class AnthropicModel(Model):
    def __init__(self, model_name: str | None = None):
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise RuntimeError("ANTHROPIC_API_KEY not set")
        import anthropic

        self._client = anthropic.Anthropic(api_key=api_key)
        self._model = model_name or os.environ.get("ROT_DETECTOR_MODEL", "claude-haiku-4-5-20251001")

    def answer(self, transcript: str, question: str) -> str:
        prompt = f"{transcript}\n\nUser: {question}\nAssistant:"
        resp = self._client.messages.create(
            model=self._model,
            max_tokens=100,
            messages=[{"role": "user", "content": prompt}],
        )
        return resp.content[0].text if resp.content else ""


class OpenAIModel(Model):
    def __init__(self, model_name: str | None = None):
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY not set")
        import openai

        self._client = openai.OpenAI(api_key=api_key)
        self._model = model_name or os.environ.get("ROT_DETECTOR_MODEL", "gpt-4o-mini")

    def answer(self, transcript: str, question: str) -> str:
        resp = self._client.chat.completions.create(
            model=self._model,
            messages=[
                {"role": "user", "content": f"{transcript}\n\nQuestion: {question}"},
            ],
            max_tokens=100,
        )
        return resp.choices[0].message.content or ""


class SyntheticDecayModel(Model):
    """A controllable test double, NOT a real model.

    Simulates a known accuracy-vs-depth curve: full `base_accuracy` up to
    `decay_start` tokens, then linearly decaying to `floor_accuracy` over
    the next `decay_span` tokens. Exists so the harness/plot/detector
    pipeline can be verified against a ground-truth curve independent of
    real API access — it "cheats" by knowing each probe's expected answer,
    which a real model obviously would not have access to.
    """

    def __init__(
        self,
        probes: list[Probe],
        decay_start: int,
        decay_span: int,
        base_accuracy: float = 0.95,
        floor_accuracy: float = 0.05,
        seed: int = 0,
    ):
        self._by_question = {p.question: p.expected_answer_substring for p in probes}
        self.decay_start = decay_start
        self.decay_span = decay_span
        self.base_accuracy = base_accuracy
        self.floor_accuracy = floor_accuracy
        self._rng = random.Random(seed)

    def accuracy_at(self, depth: int) -> float:
        if depth <= self.decay_start:
            return self.base_accuracy
        frac = min(1.0, (depth - self.decay_start) / self.decay_span)
        return self.base_accuracy - frac * (self.base_accuracy - self.floor_accuracy)

    def answer(self, transcript: str, question: str) -> str:
        depth = token_count(transcript)
        p_correct = self.accuracy_at(depth)
        expected = self._by_question.get(question, "")
        if self._rng.random() < p_correct:
            return f"It's {expected}."
        return "I don't see that detail in our conversation."
