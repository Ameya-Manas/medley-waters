"""Messages to tokens with the model's own chat template (SPEC FT-8, FT-9, FT-18).

Training, evaluation and prediction all build prompts here, so the model is always
asked in exactly the format it was trained on, with thinking switched off.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .settings import FinetuneError

IGNORE = -100  # label of tokens that do not count in the loss
_PROBE = "PROBEANSWER"


@dataclass
class Encoded:
    input_ids: list[int]
    labels: list[int]

    def __len__(self) -> int:
        return len(self.input_ids)

    @property
    def n_answer(self) -> int:
        return sum(1 for x in self.labels if x != IGNORE)


class Chat:
    def __init__(self, tokenizer) -> None:
        if not getattr(tokenizer, "chat_template", None):
            raise FinetuneError("This model has no chat template. Choose an instruction-tuned (chat) model, "
                                "e.g. Qwen/Qwen3.5-2B")
        self.tok = tokenizer
        self.end = self._end_of_turn()

    def render(self, messages: list[dict[str, str]], generate: bool = False) -> str:
        try:
            return self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=generate,
                                                enable_thinking=False)
        except Exception as exc:  # jinja's raise_exception: e.g. no system role
            raise FinetuneError(f"The model's chat template refused a conversation: {exc}") from exc

    def _end_of_turn(self) -> str:
        """The text that closes an answer, such as <|im_end|>: training on it teaches the
        model to stop."""
        text = self.render([{"role": "user", "content": "hi"}, {"role": "assistant", "content": _PROBE}])
        tail = text.rsplit(_PROBE, 1)[-1]
        # Some templates add more after the end marker; stop at the first special token.
        found = [(tail.index(t), t) for t in self.tok.all_special_tokens if t and t in tail]
        if found:
            at, token = min(found)
            return tail[:at] + token
        return tail.strip() or self.tok.eos_token or ""

    def ids(self, text: str) -> list[int]:
        return self.tok(text, add_special_tokens=False)["input_ids"]

    @property
    def stop_ids(self) -> list[int]:
        end = self.ids(self.end)
        stops = {self.tok.eos_token_id, end[-1] if end else None}
        return sorted(i for i in stops if i is not None)

    @property
    def pad_id(self) -> int:
        return self.tok.pad_token_id if self.tok.pad_token_id is not None else self.stop_ids[0]

    def prompt_ids(self, context: list[dict[str, str]]) -> list[int]:
        return self.ids(self.render(context, generate=True))

    def encode(self, context: list[dict[str, str]], answer: str) -> Encoded:
        """One question (with any earlier turns) and its answer; only the answer counts."""
        p, a = self.prompt_ids(context), self.ids(answer + self.end)
        return Encoded(p + a, [IGNORE] * len(p) + a)

    def encode_training(self, messages: list[dict[str, str]]) -> list[Encoded]:
        """All assistant turns of a conversation (FT-8).

        One sequence when the template writes earlier turns the way the model generated
        them. Some templates rewrite history (Qwen3.5 removes the thinking block of old
        turns); then each assistant turn becomes its own example, so every turn is trained
        behind exactly the prompt it will see in use.
        """
        turns = [i for i, m in enumerate(messages) if m["role"] == "assistant"]
        if len(turns) == 1 and turns[0] == len(messages) - 1:
            return [self.encode(messages[:-1], messages[-1]["content"])]
        full = self.render(messages)
        spans, at = [], 0
        for i in turns:
            prompt = self.render(messages[:i], generate=True)
            target = messages[i]["content"] + self.end
            if len(prompt) < at or not full.startswith(prompt + target):
                return [self.encode(messages[:j], messages[j]["content"]) for j in turns]
            spans.append((at, len(prompt), len(prompt) + len(target)))
            at = len(prompt) + len(target)
        ids: list[int] = []
        labels: list[int] = []
        for start, mid, stop in spans:
            p, a = self.ids(full[start:mid]), self.ids(full[mid:stop])
            ids += p + a
            labels += [IGNORE] * len(p) + a
        return [Encoded(ids, labels)]


def pick_max_length(lengths: list[int], asked: Any, model_limit: Any, cap: int) -> int:
    """FT-9: everything when no example is much longer than the rest, otherwise the 99th
    percentile; never above the cap or what the model can read."""
    limit = min(cap, model_limit) if model_limit else cap
    if asked:
        if model_limit and asked > model_limit:
            raise FinetuneError(f"--max-length {asked} is more than this model can read ({model_limit})")
        return int(asked)
    ordered = sorted(lengths)
    longest = ordered[-1]
    p99 = ordered[min(len(ordered) - 1, int(len(ordered) * 0.99))]
    keep = longest if longest <= max(512, 1.5 * p99) else p99
    return int(min(keep, limit))
