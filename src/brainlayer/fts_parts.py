"""Rank a full-text query in parts, so a stopped clock keeps every part already ranked.

FTS5 hands back nothing until it has scored every matching row, so a query with a few common
words either finishes or loses everything. Here the rows holding the query's rarest words are
ranked first, then the rows holding only its more common words.

A row's best score over the parts is the score the whole query would give it, so the parts merge
into the list the whole query returns. Ranking can also end early, once the words that are left
could not lift a row into the list.

Later parts rank earlier rows again, on fewer words. Excluding them with NOT would save that work,
but SQLite 3.51 scores a phrase wrongly under AND inside NOT (3.55 does not).
"""

from __future__ import annotations

import math
from typing import Callable, Iterator

# Each later part may be this much larger, because every part recounts its common words.
_GROWTH = 4
# FTS5's bm25() gives one word at most idf * (k1 + 1), with k1 = 1.2 and column weights of 1.
_MAX_TERM_WEIGHT = 2.2
_MIN_IDF = 1e-6

Row = tuple


class ClockStopped(Exception):
    """The deadline passed before this statement finished."""


def _any(terms: list[str]) -> str:
    return "(" + " OR ".join(terms) + ")"


def _score_ceiling(terms: list[str], sizes: dict[str, int], top_rowid: int) -> float:
    """The best score a row can reach on these terms. A repeated term counts each time, as in FTS5.

    The highest rowid stands in for the row count. It is never lower, so the ceiling is never too low.
    """
    return _MAX_TERM_WEIGHT * sum(
        max(_MIN_IDF, math.log((max(top_rowid - sizes[term], 0) + 0.5) / (sizes[term] + 0.5))) for term in terms
    )


def _merge(best: list[Row], part: list[Row], limit: int) -> list[Row]:
    """Best score per chunk. Rows are (chunk_id, rank, ..., rowid) and a lower rank is better."""
    by_id: dict[str, Row] = {}
    for row in (*best, *part):
        held = by_id.get(row[0])
        if held is None or row[1] < held[1]:
            by_id[row[0]] = row
    # Rounding hides the float noise of adding the same words in another order. Ties go to the older row, as in FTS5.
    return sorted(by_id.values(), key=lambda row: (round(row[1], 9), row[-1]))[:limit]


def rank_in_parts(
    terms: list[str],
    limit: int,
    top_rowid: int,
    part_rows: int,
    *,
    count: Callable[[str, int | None], int],
    edge: Callable[[str, int | None, int], int | None],
    fetch: Callable[[str, int | None, int | None], list[Row]],
) -> tuple[list[Row], bool]:
    """Return the best rows and whether that list is complete.

    ``terms`` are FTS5 expressions joined by OR. A query of any other shape is passed as one term.
    ``part_rows`` is how many matching rows the first part may rank.
    ``count(match, cap)`` counts matching rows, up to ``cap``.
    ``edge(match, below, n)`` is the rowid of the n-th newest match under ``below``, or None.
    ``fetch(match, low, high)`` ranks matches with low <= rowid < high, best first, at most ``limit``.
    Each callable raises ClockStopped when time runs out.
    """
    best: list[Row] = []

    def slices(match: str, size: int) -> Iterator[tuple[int | None, int | None]]:
        """The first part must fit the clock. If its rarest word is common, take the newest rows first."""
        high, step = None, part_rows
        while size > part_rows and (low := edge(match, high, step)) is not None:
            yield low, high
            high, step = low, step * _GROWTH
        yield None, high

    try:
        sizes = {term: count(term, part_rows + 1) for term in dict.fromkeys(terms)}
        rest = sorted((term for term in terms if sizes[term]), key=sizes.__getitem__)
        room = part_rows

        def settle() -> None:
            """Replace capped counts by exact ones. Late, since counting a common word reads all of its rows."""
            sizes.update({term: count(term, None) for term in dict.fromkeys(rest) if sizes[term] == part_rows + 1})
            rest.sort(key=sizes.__getitem__)

        while rest:
            if len(rest) > 1 and sizes[rest[0]] > part_rows:
                settle()
            gate = [rest.pop(0)]
            size = sizes[gate[0]]
            while rest and size + sizes[rest[0]] <= room:
                size += sizes[rest[0]]
                gate.append(rest.pop(0))
            match = _any(gate)
            for low, high in slices(match, size) if not best else [(None, None)]:
                best = _merge(best, fetch(match, low, high), limit)
            if rest:
                # Rows that also hold a later word were scored without it above. This is their full score.
                best = _merge(best, fetch(f"{match} AND {_any(rest)}", None, None), limit)
                settle()
                if len(best) == limit and -best[-1][1] > _score_ceiling(rest, sizes, top_rowid):
                    break
            room *= _GROWTH
    except ClockStopped:
        return best, False
    return best, True
