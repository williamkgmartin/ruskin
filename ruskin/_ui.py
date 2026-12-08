"""Lightweight, zero-dependency terminal UI formatting helpers for ``ruskin``."""
from __future__ import annotations

import os
import sys
from typing import TextIO


def supports_color(stream: TextIO | None = None) -> bool:
    """Return True when ANSI color escapes should be emitted to ``stream``."""
    if os.environ.get("NO_COLOR") is not None:
        return False
    if os.environ.get("FORCE_COLOR", "").strip() not in ("", "0"):
        return True
    s = sys.stdout if stream is None else stream
    try:
        return bool(s.isatty()) and os.environ.get("TERM", "") != "dumb"
    except Exception:
        return False


def supports_unicode(stream: TextIO | None = None) -> bool:
    s = sys.stdout if stream is None else stream
    enc = (getattr(s, "encoding", None) or "utf-8").lower()
    return "utf" in enc


class Style:
    """Minimal ANSI styler that gracefully degrades to plain text when piped."""

    def __init__(self, *, color: bool | None = None, stream: TextIO | None = None):
        self.stream = sys.stdout if stream is None else stream
        self.color = supports_color(self.stream) if color is None else color
        self.unicode = supports_unicode(self.stream)

    def _wrap(self, code: str, text: str) -> str:
        return f"\033[{code}m{text}\033[0m" if self.color else text

    def bold(self, text: str) -> str:
        return self._wrap("1", text)

    def dim(self, text: str) -> str:
        return self._wrap("2", text)

    def cyan(self, text: str) -> str:
        return self._wrap("36", text)

    def green(self, text: str) -> str:
        return self._wrap("32", text)

    def yellow(self, text: str) -> str:
        return self._wrap("33", text)

    def red(self, text: str) -> str:
        return self._wrap("31", text)

    def bold_cyan(self, text: str) -> str:
        return self._wrap("1;36", text)

    def bold_green(self, text: str) -> str:
        return self._wrap("1;32", text)

    def bold_yellow(self, text: str) -> str:
        return self._wrap("1;33", text)

    def bold_red(self, text: str) -> str:
        return self._wrap("1;31", text)

    def badge(self, level: str) -> str:
        """Render a compact status badge for ``ok`` / ``warn`` / ``fail`` / ``info``."""
        lvl = level.lower()
        if lvl in ("ok", "pass"):
            sym = "✓" if self.unicode else "OK"
            return self.bold_green(sym)
        if lvl == "warn":
            sym = "!" if self.unicode else "WARN"
            return self.bold_yellow(sym)
        if lvl in ("fail", "error"):
            sym = "✗" if self.unicode else "FAIL"
            return self.bold_red(sym)
        sym = "•" if self.unicode else "-"
        return self.dim(sym)

    def section(self, title: str) -> str:
        return self.bold(title)

    def kv(self, label: str, value: str, *, width: int = 16, status: str | None = None) -> str:
        prefix = f"  {self.badge(status)} " if status else "    "
        key = f"{label:<{width}}"
        return f"{prefix}{self.dim(key)} {value}"

    def hint(self, label: str, body: str) -> str:
        return f"  {self.bold_cyan(label)} {body}"

    def error_line(self, message: str) -> str:
        return f"{self.bold_red('Error:')} {message}"


def print_status(message: str, *, stream: TextIO | None = None) -> None:
    """Print an ephemeral status line on interactive TTYs (no-op when piped)."""
    s = sys.stderr if stream is None else stream
    try:
        if s.isatty():
            s.write(f"\r\033[2K{message}")
            s.flush()
    except Exception:
        pass


def clear_status(*, stream: TextIO | None = None) -> None:
    """Clear an ephemeral status line on interactive TTYs."""
    s = sys.stderr if stream is None else stream
    try:
        if s.isatty():
            s.write("\r\033[2K")
            s.flush()
    except Exception:
        pass
