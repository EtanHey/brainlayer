"""Rank a full-text query so that a stopped clock can still leave good rows.

FTS5 hands back nothing until it has scored every matching row, so a query with a few common words
either finishes or loses everything. Here the rows holding the query's rarest words are ranked first.
Often that settles the list: FTS5 caps what one word can add to a score, so the common words that are
left could not lift another row into it. If not, the words that still could are ranked too, or the
whole query as one statement when that is no dearer. A query of only common words usually runs as one
statement straight away, so a stopped clock can still leave it with nothing.

A finished list has the same rows in the same order as the whole query's, except among rows whose
scores are equal to within float noise (1 part in 10^12). Which of those comes first, or takes the last
place, may differ: parts add a row's words up in another order, which can move the last bits of its
score. Rows seen to be that close are scored again by the whole query, but a tie can go unseen.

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
# Before a small query runs as one statement, its rarest word is ranked, plus more rare words while they
# hold at most 1 in this many of its matches.
_FIRST_SHARE = 4
# Far above the noise of adding a query's words in another order, far below any real difference.
_NOISE = 1e-12
# Scoring one row again counts every word again, so past this many rows one statement is cheaper.
_MAX_RESCORED = 12
# Telling a true tie from noise reads whole notes, about 0.1 s for this much text. Past it, ties go unseen.
_MAX_TIE_TEXT = 1_000_000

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
    twins = twins and sum(len(str(row[2])) for row in best) <= _MAX_TIE_TEXT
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


class _Ranking:
    """One query's ranking so far. The callables and arguments are those of rank_in_parts."""

    def __init__(self, terms, limit, top_rowid, part_rows, count, edge, fetch):
        self.terms, self.limit, self.top_rowid, self.part_rows = terms, limit, top_rowid, part_rows
        self.count, self.edge, self.fetch = count, edge, fetch
        self.whole = " OR ".join(terms)
        self.best: list[Row] = []
        self.sizes: dict[str, int] = {}
        self.by_size: list[str] = []
        self.gate: list[str] = []  # The words whose rows are ranked, rarest first.
        self.unfinished: dict[str, int] = {}  # Words counted only up to the cap, and where to go on.

    def run(self) -> list[Row]:
        self.count_up_to_one_part()
        self.pick_rare_words()
        if self.one_statement_fits():
            self.keep_rarest_rows()
            return self.one_statement()
        if not self.gate:
            # No word is rare enough to start from, so the newest rows are the safe part.
            self.best = self.fetch(self.whole, self.edge(self.whole, self.part_rows), None, self.limit)
            return self.one_statement()
        self.rank_gate()
        self.finish_counts()
        rows = self.in_query_order() if self.settled() or self.settle_with_more_words() else None
        return self.one_statement() if rows is None else rows

    def one_statement(self) -> list[Row]:
        return self.fetch(self.whole, None, None, self.limit)

    def count_up_to_one_part(self) -> None:
        for term in dict.fromkeys(self.terms):
            self.sizes[term], last = self.count(term, 0, self.part_rows + 1)
            if self.sizes[term] > self.part_rows:
                self.unfinished[term] = last
        self.by_size = sorted((term for term in self.sizes if self.sizes[term]), key=self.sizes.__getitem__)

    def finish_counts(self) -> None:
        for term in list(self.unfinished):
            self.sizes[term] += self.count(term, self.unfinished.pop(term), None)[0]
        self.by_size.sort(key=self.sizes.__getitem__)

    def pick_rare_words(self) -> None:
        room = self.part_rows
        for term in self.by_size:
            room -= self.sizes[term]
            if room < 0:
                break
            self.gate.append(term)

    def one_statement_fits(self) -> bool:
        """Whether the whole query is small enough to run at once."""
        parts = _SMALL_QUERY_PARTS
        if not self.gate:
            parts = _COMMON_QUERY_PARTS
            self.finish_counts()
            self.pick_rarest_common_word()
        return not self.unfinished and sum(self.sizes[term] for term in self.terms) <= parts * self.part_rows

    def keep_rarest_rows(self) -> None:
        """Rank the rarest words' rows first, so that a clock that stops the one statement leaves them."""
        if not self.gate or not self.left_out() or self.gate_rows() > self.part_rows:
            return  # The query has only common words, or all of it is one part.
        total = sum(self.sizes[term] for term in self.terms)
        while len(self.gate) > 1 and _FIRST_SHARE * self.gate_rows() > total:
            self.gate.pop()
        self.best = self.fetch(self.gated(), None, None, self.limit)

    def pick_rarest_common_word(self) -> None:
        rarest = self.by_size[:1]
        if len(self.terms) > 1 and rarest and self.sizes[rarest[0]] <= _SMALL_QUERY_PARTS * self.part_rows:
            self.gate = rarest

    def left_out(self) -> list[str]:
        return [term for term in self.terms if self.sizes[term] and term not in self.gate]

    def gate_rows(self) -> int:
        return sum(self.sizes[term] for term in self.gate)

    def gated(self) -> str:
        return _any([term for term in self.terms if term in self.gate])  # Repeats too: each one adds to a score.

    def rank_gate(self) -> None:
        """Rank every row holding a gate word."""
        keep = self.limit + 1
        steps = [self.gated()]  # Leaves the other words out of the scores.
        rest = self.left_out()
        if rest:  # Full scores, but this has to read the common words, which can take all the time there is.
            steps.insert(1 if self.gate_rows() <= self.part_rows else 0, f"{self.gated()} AND {_any(rest)}")
        for match in steps:
            self.best = _merge(self.best, self.fetch(match, None, None, keep), keep)

    def settled(self) -> bool:
        """No row without a gate word can reach the list. The margin covers float noise."""
        if len(self.best) < self.limit:
            return False
        ceiling = _score_ceiling(self.left_out(), self.sizes, self.top_rowid)
        return -self.best[self.limit - 1][1] > ceiling * (1 + _NOISE)

    def settle_with_more_words(self) -> bool:
        """Rank just the words that could still lift a row into the list, if that beats ranking them all."""
        if len(self.best) < self.limit:
            return False
        while not self.settled():
            self.gate.append(next(term for term in self.by_size if term not in self.gate))
        if 2 * self.gate_rows() >= sum(self.sizes.values()):
            return False
        self.rank_gate()
        return True

    def in_query_order(self) -> list[Row] | None:
        """The settled list with the noise that can be seen removed, or None if one statement is cheaper."""
        unsure = _unsure(self.best, self.terms, self.sizes, self.top_rowid)
        # At the cut, rows that were not fetched may tie as well.
        if len(unsure) > _MAX_RESCORED or {self.limit - 1, self.limit} <= set(unsure):
            return None
        for place in unsure:
            rowid = self.best[place][-1]
            self.best[place] = self.fetch(self.whole, rowid, rowid + 1, 1)[0]
        return sorted(self.best, key=lambda row: (row[1], row[-1]))[: self.limit]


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
    """Return the best rows and whether that is the whole query's list (up to float noise, see above).

    ``terms`` are FTS5 expressions joined by OR. A query of any other shape is passed as one term.
    ``part_rows`` is how many matching rows the first part may rank.
    ``count(match, above, cap)`` counts matches with rowid > above, up to ``cap``, and gives the last rowid.
    ``edge(match, n)`` is the rowid of the n-th newest match, or None.
    ``fetch(match, low, high, n)`` ranks matches with low <= rowid < high, best first, at most ``n``.
    Each callable raises ClockStopped when time runs out.
    """
    ranking = _Ranking(terms, limit, top_rowid, part_rows, count, edge, fetch)
    try:
        return ranking.run(), True
    except ClockStopped:
        return ranking.best[:limit], False
