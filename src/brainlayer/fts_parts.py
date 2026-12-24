"""Rank a full-text query so that a stopped clock still leaves its best rows.

FTS5 hands back nothing until it has scored every matching row, so a query with a few common words
either finishes or loses everything. Here the rows holding the query's rarest words are ranked first.
Often that settles the list: FTS5 caps what one word can add to a score, so the common words that are
left could not lift another row into it. If not, the words that still could are ranked too, or the
whole query as one statement when that is no dearer.

A finished list is the one the whole query returns, in the same order. Parts add a row's words up in
another order, which can move the last bits of its score, so rows that close are scored again by the
whole query.

Excluding ranked rows with NOT would save work, but SQLite 3.51 scores a phrase wrongly under AND
inside NOT (3.55 does not).
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Callable

# FTS5's bm25() gives one word at most idf * (k1 + 1), with k1 = 1.2 and column weights of 1.
_MAX_TERM_WEIGHT = 2.2
_MIN_IDF = 1e-6
# Up to this many parts' worth of matches, one statement costs less than ranking in parts.
_SMALL_QUERY_PARTS = 4
# A query of only common words gains little from parts, and they would cost it the time to finish.
# Up to this many parts' worth of matches it usually fits the clock, so it runs as one statement.
_COMMON_QUERY_PARTS = 25
# Far above the noise of adding a query's words in another order, far below any real difference.
_NOISE = 1e-12
# Scoring one row again counts every word again, so past this many rows one statement is cheaper.
_MAX_RESCORED = 12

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


def _merge(best: list[Row], part: list[Row], keep: int) -> list[Row]:
    """Best score per chunk. Rows are (chunk_id, rank, text, ..., rowid). Ties go to the older row, as in FTS5."""
    by_id: dict[str, Row] = {}
    for row in (*best, *part):
        held = by_id.get(row[0])
        if held is None or row[1] < held[1]:
            by_id[row[0]] = row
    return sorted(by_id.values(), key=lambda row: (row[1], row[-1]))[:keep]


def _unsure(best: list[Row], terms: list[str], sizes: dict[str, int], top_rowid: int) -> list[int]:
    """Places in every run of nearly equal rows whose order may rest on float noise alone.

    Equal scores are a true tie, unless two words weigh the same: then different words can add up to
    the same score in one order and not in the other. Words on over half of the rows all weigh the same.
    """
    counts = [size for size in sizes.values() if size]
    twins = len(set(counts)) < len(counts) or sum(size > top_rowid / 4 for size in counts) > 1
    words = sorted(set(re.findall(r"\w+", " ".join(terms).lower())))

    def held(row: Row) -> list[int]:
        found = Counter(re.findall(r"\w+", str(row[2]).lower()))
        return [found[word] for word in words]

    places: list[int] = []
    start, noisy = 0, False
    for place in range(1, len(best) + 1):
        row, after = best[place - 1], best[place] if place < len(best) else None
        if after is not None and after[1] - row[1] <= _NOISE * -row[1]:
            noisy = noisy or after[1] != row[1] or (twins and held(after) != held(row))
            continue
        if noisy:
            places.extend(range(start, place))
        start, noisy = place, False
    return places


def rank_in_parts(
    terms: list[str],
    limit: int,
    top_rowid: int,
    part_rows: int,
    *,
    count: Callable[[str, int, int | None], tuple[int, int]],
    edge: Callable[[str, int], int | None],
    fetch: Callable[[str, int | None, int | None, int], list[Row]],
) -> tuple[list[Row], bool]:
    """Return the best rows and whether that is the whole query's list.

    ``terms`` are FTS5 expressions joined by OR. A query of any other shape is passed as one term.
    ``part_rows`` is how many matching rows the first part may rank.
    ``count(match, above, cap)`` counts matches with rowid > above, up to ``cap``, and gives the last rowid.
    ``edge(match, n)`` is the rowid of the n-th newest match, or None.
    ``fetch(match, low, high, n)`` ranks matches with low <= rowid < high, best first, at most ``n``.
    Each callable raises ClockStopped when time runs out.
    """
    whole = " OR ".join(terms)
    best: list[Row] = []
    sizes: dict[str, int] = {}
    gate: list[str] = []  # The words whose rows are ranked, rarest first.
    unfinished: dict[str, int] = {}  # Words counted only up to the cap, and where to go on.

    def left_out() -> list[str]:
        return [term for term in terms if sizes[term] and term not in gate]

    def rank() -> None:
        """Rank every row holding a gate word."""
        nonlocal best
        gated = _any([term for term in terms if term in gate])  # With repeats, since each one adds to a score.
        rest = left_out()
        if rest:  # First, because these are full scores. The next statement leaves the other words out.
            best = _merge(best, fetch(f"{gated} AND {_any(rest)}", None, None, limit + 1), limit + 1)
        best = _merge(best, fetch(gated, None, None, limit + 1), limit + 1)

    def settled() -> bool:
        """No row without a gate word can reach the list. The margin covers float noise."""
        return len(best) >= limit and -best[limit - 1][1] > _score_ceiling(left_out(), sizes, top_rowid) * (1 + _NOISE)

    def in_query_order() -> list[Row] | None:
        """The settled list with noise removed, or None if one statement is the cheaper way."""
        unsure = _unsure(best, terms, sizes, top_rowid)
        if len(unsure) > _MAX_RESCORED or {limit - 1, limit} <= set(unsure):  # At the cut, unseen rows may tie as well.
            return None
        for place in unsure:
            rowid = best[place][-1]
            best[place] = fetch(whole, rowid, rowid + 1, 1)[0]
        return sorted(best, key=lambda row: (row[1], row[-1]))[:limit]

    def finish_counts() -> None:
        for term in list(unfinished):
            sizes[term] += count(term, unfinished.pop(term), None)[0]
        by_size.sort(key=sizes.__getitem__)

    def one_statement_fits(parts: int) -> bool:
        return not unfinished and sum(sizes[term] for term in terms) <= parts * part_rows

    try:
        for term in dict.fromkeys(terms):
            sizes[term], last = count(term, 0, part_rows + 1)
            if sizes[term] > part_rows:
                unfinished[term] = last
        by_size = sorted((term for term in sizes if sizes[term]), key=sizes.__getitem__)
        for term in by_size:
            if sum(sizes[held] for held in gate) + sizes[term] > part_rows:
                break
            gate.append(term)

        if gate:
            whole_first = one_statement_fits(_SMALL_QUERY_PARTS)
        else:
            finish_counts()
            whole_first = one_statement_fits(_COMMON_QUERY_PARTS)
            if len(terms) > 1 and by_size and sizes[by_size[0]] <= _SMALL_QUERY_PARTS * part_rows:
                gate.append(by_size[0])
        if whole_first:
            return fetch(whole, None, None, limit), True
        if not gate:
            # No word is rare enough to start from, so the newest rows are the safe part.
            best = fetch(whole, edge(whole, part_rows), None, limit)
            return fetch(whole, None, None, limit), True

        rank()
        finish_counts()
        done = settled()
        if not done and len(best) >= limit:
            # Rank just the words that could still lift a row into the list, if that beats ranking them all.
            while not settled():
                gate.append(next(term for term in by_size if term not in gate))
            if 2 * sum(sizes[term] for term in gate) < sum(sizes.values()):
                rank()
                done = True
        if done and (rows := in_query_order()) is not None:
            return rows, True
        return fetch(whole, None, None, limit), True
    except ClockStopped:
        return best[:limit], False
