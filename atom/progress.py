"""How far slow work is. The app listens while somebody waits for a measurement, everywhere else say() does nothing."""
from __future__ import annotations

from contextvars import ContextVar
from typing import Callable

listener: ContextVar[Callable[[str], None] | None] = ContextVar("listener", default=None)


def say(text: str) -> None:
    if hears := listener.get():
        hears(text)
