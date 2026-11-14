"""Hard limits on steps, tokens and wall-clock time for one question."""
from __future__ import annotations

import time
from dataclasses import dataclass, field


@dataclass
class Budget:
    max_steps: int = 8
    max_tokens: int = 40_000
    max_seconds: float = 120.0
    steps: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    _start: float = field(default_factory=time.time)

    @property
    def tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    @property
    def seconds(self) -> float:
        return time.time() - self._start

    def charge(self, prompt_tokens: int, completion_tokens: int, step: bool = True) -> None:
        self.prompt_tokens += prompt_tokens
        self.completion_tokens += completion_tokens
        if step:
            self.steps += 1

    def exceeded(self) -> str | None:
        """Return the reason the budget is spent, or None if there is room left."""
        if self.steps >= self.max_steps:
            return f"step limit ({self.max_steps})"
        if self.tokens >= self.max_tokens:
            return f"token limit ({self.max_tokens})"
        if self.seconds >= self.max_seconds:
            return f"time limit ({self.max_seconds:.0f}s)"
        return None
