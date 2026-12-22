"""The processes of one training job, one per GPU (SPEC FT-17).

Every process holds the whole model. PyTorch averages their gradients at each update, so
together they behave like one process with a larger batch. The few places that must agree
(what fits in memory, when time is up) or combine results (scoring) go through here.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Team:
    rank: int = 0
    size: int = 1

    @classmethod
    def current(cls) -> "Team":
        """The process group Ray Train has set up, or a team of one outside a job."""
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized():
            return cls(dist.get_rank(), dist.get_world_size())
        return cls()

    @property
    def lead(self) -> bool:
        """The one process that writes files and progress."""
        return self.rank == 0

    def gather(self, value: Any) -> list[Any]:
        """Everyone's value, in rank order, on every process. Every process must call it."""
        if self.size == 1:
            return [value]
        import torch.distributed as dist

        out: list[Any] = [None] * self.size
        dist.all_gather_object(out, value)
        return out

    def wait(self) -> None:
        self.gather(None)

    def share(self, items: list) -> list:
        """This process's part of a list; `merge` puts the parts back in order."""
        return items[self.rank::self.size]

    def merge(self, part: list) -> list:
        parts = self.gather(list(part))
        out: list[Any] = [None] * sum(map(len, parts))
        for r, p in enumerate(parts):
            out[r::self.size] = p
        return out
