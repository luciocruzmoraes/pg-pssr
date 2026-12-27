"""Parser for the SIGAA weekly-schedule code used by UFRN.

A code looks like ``35N12``:

* ``35``  -> weekdays, SIGAA numbering (2 = Monday ... 7 = Saturday);
* ``N``   -> shift (``M`` morning, ``T`` afternoon, ``N`` evening);
* ``12``  -> the periods ("aulas") inside that shift.

A ``descricao_horario`` cell may hold several blocks, each optionally followed
by a date range, e.g.::

    23456M123456  23456T12345 (21/10/2019 - 07/12/2019)

The date ranges matter for intensive/modular courses but not for the weekly
timetable, so they are stripped and every block is merged into a single set of
weekly slots.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

#: SIGAA weekday digit -> (index, human name). 1 (Sunday) never appears.
WEEKDAYS: dict[int, str] = {
    2: "Segunda", 3: "Terça", 4: "Quarta",
    5: "Quinta", 6: "Sexta", 7: "Sábado",
}
DAY_INDEX: dict[int, int] = {digit: i for i, digit in enumerate(sorted(WEEKDAYS))}

SHIFTS: dict[str, str] = {"M": "Manhã", "T": "Tarde", "N": "Noite"}
SHIFT_INDEX: dict[str, int] = {"M": 0, "T": 1, "N": 2}

#: Periods actually offered per shift at UFRN (night has 5, not 6).
PERIODS_PER_SHIFT: dict[str, int] = {"M": 6, "T": 6, "N": 5}

#: Total slots in the weekly grid, laid out as day -> shift -> period.
SLOTS_PER_DAY = sum(PERIODS_PER_SHIFT.values())
N_SLOTS = len(WEEKDAYS) * SLOTS_PER_DAY

_BLOCK = re.compile(r"(?<![0-9A-Za-z])([2-7]+)([MTN])([1-6]+)(?![0-9A-Za-z])")
_DATE_RANGE = re.compile(r"\([^)]*\)")

#: Offset of the first period of each shift inside a day.
_SHIFT_OFFSET: dict[str, int] = {}
_running = 0
for _shift in ("M", "T", "N"):
    _SHIFT_OFFSET[_shift] = _running
    _running += PERIODS_PER_SHIFT[_shift]


def slot_index(day_digit: int, shift: str, period: int) -> int:
    """Flat index of one (weekday, shift, period) cell of the weekly grid."""
    return (
        DAY_INDEX[day_digit] * SLOTS_PER_DAY
        + _SHIFT_OFFSET[shift]
        + (period - 1)
    )


def slot_label(index: int) -> str:
    """Inverse of :func:`slot_index`, as a readable ``Segunda M1`` label."""
    day, rest = divmod(index, SLOTS_PER_DAY)
    day_digit = sorted(WEEKDAYS)[day]
    for shift in ("M", "T", "N"):
        size = PERIODS_PER_SHIFT[shift]
        if rest < size:
            return f"{WEEKDAYS[day_digit]} {shift}{rest + 1}"
        rest -= size
    raise ValueError(f"slot index out of range: {index}")


def slot_parts(index: int) -> tuple[int, str, int]:
    """``(day index, shift letter, period number)`` of a flat slot index."""
    day, rest = divmod(index, SLOTS_PER_DAY)
    for shift in ("M", "T", "N"):
        size = PERIODS_PER_SHIFT[shift]
        if rest < size:
            return day, shift, rest + 1
        rest -= size
    raise ValueError(f"slot index out of range: {index}")


@dataclass(frozen=True)
class Horario:
    """A parsed ``descricao_horario``."""

    raw: str
    slots: tuple[int, ...]
    blocks: tuple[tuple[str, str, str], ...]

    @property
    def n_aulas(self) -> int:
        return len(self.slots)

    @property
    def days(self) -> frozenset[int]:
        return frozenset(s // SLOTS_PER_DAY for s in self.slots)

    @property
    def shifts(self) -> frozenset[str]:
        return frozenset(slot_parts(s)[1] for s in self.slots)


def parse(raw: object) -> Horario | None:
    """Parse a ``descricao_horario`` cell; ``None`` when nothing is recognised.

    Periods above what the shift offers (``N6``) are dropped rather than
    raising: a handful of rows in the open data carry them.
    """
    if not isinstance(raw, str) or not raw.strip():
        return None

    text = _DATE_RANGE.sub(" ", raw)
    blocks = _BLOCK.findall(text)
    if not blocks:
        return None

    slots: set[int] = set()
    for days, shift, periods in blocks:
        limit = PERIODS_PER_SHIFT[shift]
        for day in days:
            for period in periods:
                if 1 <= int(period) <= limit:
                    slots.add(slot_index(int(day), shift, int(period)))

    if not slots:
        return None
    return Horario(raw=raw, slots=tuple(sorted(slots)), blocks=tuple(blocks))


def pattern_key(slots) -> tuple[int, ...]:
    """Canonical, hashable form of a weekly pattern."""
    return tuple(sorted(slots))
