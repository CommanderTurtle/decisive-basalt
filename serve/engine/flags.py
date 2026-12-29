"""Reading engine flags from a list of command-line words."""
from __future__ import annotations


def debug_gap_words(debug: bool, known, margs: list[str]) -> list[str]:
    """The engine words --debug adds to turn the engine's decode-gap warnings on: none when the engine does not know
    the flag or the model's own args already carry one."""
    if not debug or known is None or "--gap-warnings" not in known:
        return []
    return [] if any(w == "--gap-warnings" or w.startswith("--gap-warnings=") for w in margs) else ["--gap-warnings"]


def debug_trace_words(debug: bool, known, margs: list[str]) -> list[str]:
    """The engine words --debug adds to turn the engine's flight recorder on: none when the engine does not know
    the flag or the model's own args already carry one."""
    if not debug or known is None or "--trace-ring" not in known:
        return []
    return [] if any(w == "--trace-ring" or w.startswith("--trace-ring=") for w in margs) else ["--trace-ring"]


def flag_index(words: list[str], flag: str) -> int | None:
    """The index of the last `flag` in `words` (the engine's parser lets a later one win), or None."""
    return next((i for i in range(len(words) - 1, -1, -1) if words[i] == flag), None)


def flag_value(words: list[str], flag: str) -> str | None:
    """The word after the last `flag`; None when absent or when no word follows."""
    i = flag_index(words, flag)
    return words[i + 1] if i is not None and i + 1 < len(words) else None


def flag_int(words: list[str], flag: str) -> int | None:
    """The whole number after the last `flag`; None when absent or when the word is not one (`8k`): the engine
    refuses that value by name, so the server must not stop on it first."""
    value = flag_value(words, flag)
    try:
        return int(value) if value is not None else None
    except ValueError:
        return None
