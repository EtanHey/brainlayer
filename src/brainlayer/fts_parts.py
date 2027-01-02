"""Rank a full-text query by scoring only the rows that can reach the list.

Finding the rows that hold a word is cheap in FTS5. Scoring a row costs about twenty times as much, and
FTS5 sorts every scored row before it hands back the first. So a question with a few common words spends
nearly all its time on rows that cannot win. Here:

* A word on at least half of the rows has a weight of 0.000001 in FTS5 and moves a score by 0.0000022 at most.
  Rows are ranked without such words. Rows closer together than those words could move them are then put
  in order by their exact scores.
* The rows holding the rarest words are ranked first. Often that settles the list: FTS5 caps what one word
  can add to a score, so the words left out could not lift another row into it. If they could, more words
  are ranked, or all of them as one statement when that is no dearer.
* Notes are read, and the caller's filters applied, only for the best rows.

For large questions without a rare word, first keep notes with the least common word and another.
Smaller questions can go straight to one statement and still leave nothing if the clock stops.

A finished list has the ids and the order of one FTS5 statement over the whole query, with equal scores
going to the older row.
"""

from __future__ import annotations

import json
import math
import random
from functools import lru_cache
from typing import Callable, NamedTuple

import apsw

# FTS5's bm25() gives one word at most idf * (k1 + 1), with k1 = 1.2, b = 0.75 and column weights of 1.
_K1, _B = 1.2, 0.75
_MAX_TERM_WEIGHT = 2.2
_MIN_IDF = 1e-6  # What FTS5 puts in place of a weight of zero or less.
# Up to this many parts' worth of matches, one statement costs less than ranking in parts.
_SMALL_QUERY_PARTS = 4
# Up to this many parts' worth of matches one statement usually fits the clock, so nothing is ranked before it.
_COMMON_QUERY_PARTS = 25
# Nine parts cover a word on 172,108 rows while limiting the size of the intersection.
_FIRST_WORD_PARTS = 9
# Without a rare word, parts start from the words that leave out at most this share of the best possible
# score. Real lists end near there, so leaving out more would only have to be ranked again.
_LEFT_OUT_SHARE = 0.3
# Far above the noise of adding a query's words in another order, far below any real difference.
_NOISE = 1e-12
# Row numbers one statement hands back: first this many, then the larger number if filters drop most notes.
_DEPTHS = (1_000, 16_000)
# Looking up one row's words is a seek per word. Past this many rows, one walk of the matches is cheaper.
_MAX_LOOKED_UP = 200

Row = tuple


class ClockStopped(Exception):
    """The deadline passed before this statement finished."""


class Hits(NamedTuple):
    """What FTS5 knows about one row: how often it holds each of the query's terms, and the sizes bm25() uses."""

    rowid: int
    index_rows: int
    index_tokens: int
    row_tokens: int
    counts: list[int]


class Index(NamedTuple):
    """The statements a ranking runs. Each raises ClockStopped when time runs out. Lower ranks are better."""

    # rows(): how many rows the index holds.
    rows: Callable[[], int]
    # first(match, cap): how many matches there are, up to cap, and the rowid of the last one counted.
    first: Callable[[str, int], tuple[int, int]]
    # count(match, above, to): matches with above < rowid <= to, or all above when to is None.
    count: Callable[[str, int, int | None], int]
    # edge(match, n): the rowid of the n-th newest match, or None.
    edge: Callable[[str, int], int | None]
    # rank(match, low, n): (rank, rowid) of the n best matches with rowid >= low, best first, then oldest first.
    rank: Callable[[str, int | None, int], list[tuple[float, int]]]
    # notes(rowids, late): the rows that pass every filter, by rowid. With late, a passed deadline is ignored.
    notes: Callable[[list[int], bool], dict[int, Row]]
    # hits(match, rowids): what FTS5 knows about these rows, or None if it cannot be asked.
    hits: Callable[[str, list[int]], list[Hits] | None]
    # rescore(match, rowids): each row's rank for this match, by one walk of all its matches.
    rescore: Callable[[str, list[int]], dict[int, float]]
    # stream(match, n): the n best rows that pass every filter, however deep they lie.
    stream: Callable[[str, int], list[Row]]


def _any(terms: list[str]) -> str:
    return "(" + " OR ".join(terms) + ")"


def _idf(size: int, index_rows: int) -> float:
    """FTS5's own weight of a word. Only zero and less become ``_MIN_IDF``: a word on just under half of
    more than two million rows weighs less than that, and FTS5 keeps it so."""
    weight = math.log((max(index_rows - size, 0) + 0.5) / (size + 0.5))
    return weight if weight > 0 else _MIN_IDF


def _score_ceiling(terms: list[str], sizes: dict[str, int], index_rows: int) -> float:
    """The best score a row can reach on these terms. A repeated term counts each time, as in FTS5."""
    return _MAX_TERM_WEIGHT * sum(_idf(sizes[term], index_rows) for term in terms)


def _bm25(weights: list[float], hits: Hits, split: int, fused: int) -> float:
    """FTS5's bm25() for one row, rounded the way a compiler may round it.

    The first ``split`` terms are multiplied and then added, the first ``fused`` divisors and all later terms
    are fused: one rounding for a multiply and its add. Apple silicon does this, in steps of eight terms.
    """
    total, average = 0.0, hits.index_tokens / hits.index_rows
    length = 1.0 - _B + _B * hits.row_tokens / average
    for place, (weight, count) in enumerate(zip(weights, hits.counts)):
        divisor = math.fma(_K1, length, count) if place < fused else count + _K1 * length
        part = count * (_K1 + 1.0) / divisor
        total = total + weight * part if place < split else math.fma(weight, part, total)
    return -total


def read_hits(api, *_args) -> str:
    """An FTS5 auxiliary function. See ``Hits``; the rowid is the statement's own column."""
    counts = [sum(map(len, api.phrase_locations(phrase))) for phrase in range(api.phrase_count)]
    return f"[{api.row_count},{api.column_total_size(-1)},{api.column_size(-1)},{counts}]"


@lru_cache(maxsize=64)
def _bm25_rounding(terms: int) -> tuple[int, int] | None:
    """The ``split`` and ``fused`` that give this SQLite's own scores for this many terms, to the last bit.

    Tried on a small index in memory. None if none does, or if this SQLite cannot be asked.
    """
    db = apsw.Connection(":memory:")
    if not hasattr(db, "register_fts5_function"):
        return None
    db.register_fts5_function("hits", read_hits)
    db.execute("CREATE VIRTUAL TABLE t USING fts5(a, b)")
    rng, words = random.Random(1), [f"w{i}" for i in range(9)]
    likely = [2**i for i in range(9)]
    notes = [[" ".join(rng.choices(words, likely, k=rng.randint(1, 40))) for _ in "ab"] for _ in range(300)]
    db.executemany("INSERT INTO t VALUES (?, ?)", notes)
    asked = [words[place % 9] for place in range(terms)]
    sizes = {word: db.execute("SELECT count(*) FROM t WHERE t MATCH ?", (word,)).fetchone()[0] for word in words}
    weights = [_idf(sizes[word], len(notes)) for word in asked]
    rows = db.execute("SELECT rank, hits(t) FROM t WHERE t MATCH ?", (" OR ".join(asked),)).fetchall()
    rows = [(rank, Hits(0, *json.loads(found))) for rank, found in rows]
    fusing = [(0, terms), (terms - terms % 8, terms)] if hasattr(math, "fma") else []
    for split, fused in [(terms, 0), *fusing]:
        if all(_bm25(weights, hits, split, fused) == rank for rank, hits in rows):
            return split, fused
    return None


class _TooDeep(Exception):
    """The list may need rows below those a statement hands back, because the filters drop so many notes."""


class _TooManyTies(_TooDeep):
    """The same, because so many rows are too close to tell apart without the words left out."""


class _Ranking:
    """One query's ranking so far. The arguments are those of rank_in_parts."""

    def __init__(self, terms: list[str], limit: int, part_rows: int, index: Index, splits: bool):
        self.terms, self.limit, self.part_rows, self.index, self.splits = terms, limit, part_rows, index, splits
        self.whole = " OR ".join(terms)
        self.best: list[Row] = []  # What a stopped clock leaves.
        self.index_rows = 0
        self.sizes: dict[str, int] = {}
        self.unfinished: dict[str, int] = {}  # Words counted only up to a cap, and where to go on.
        self.by_size: list[str] = []
        self.gate: list[str] = []  # The words whose rows are ranked, rarest first.
        self.ranked_words: list[str] = []  # The gate that ``ranks`` was made with.
        self.ranks: dict[int, float] = {}
        self.floor = 0.0  # A row that is not in ``ranks`` does not rank better than this.
        self.margin = 0.0  # The most that words left out of ``ranks`` for good can add to a score.
        self.exact = False  # Whether ``ranks`` holds the whole query's own scores, so nothing can change place.
        self.depth = _DEPTHS[0]
        self.found: dict[int, Row | None] = {}  # Notes read so far. None: a filter dropped it.

    def run(self) -> list[Row]:
        try:
            try:
                return self.run_split() if self.splits else self.run_whole()
            except _TooManyTies:
                return self.run_whole()
        except _TooDeep:
            return self.index.stream(self.whole, self.limit)

    def run_whole(self) -> list[Row]:
        """For a query that is not a list of words, or has only words that weigh nothing."""
        self.exact = True
        if self.limit > 1:  # A single row is all or nothing.
            most = _COMMON_QUERY_PARTS * self.part_rows
            if self.splits:  # Light words were counted only up to half of the rows.
                matches = sum(self.index_rows if self.is_light(term) else self.sizes[term] for term in self.sizes)
            else:
                matches = self.index.first(self.whole, most + 1)[0]
            if matches > most:
                self.keep_newest_rows(self.whole)
        self.deep_enough(lambda: self.rank([self.whole]))
        return self.best

    def run_split(self) -> list[Row]:
        self.index_rows = self.index.rows()
        self.count_up_to_one_part()
        self.pick_rare_words()
        if self.gate:
            self.rank([self.gated()])
            self.keep_what_passes()
        self.finish_counts()
        weighty = self.weighty()
        if not weighty:
            return self.run_whole()
        self.margin = self.light_ceiling()
        total = sum(self.sizes[term] for term in set(weighty))
        if not self.gate and total > _COMMON_QUERY_PARTS * self.part_rows:
            if len(self.by_size) > 1 and self.sizes[self.by_size[0]] <= _FIRST_WORD_PARTS * self.part_rows:
                if self.keep_shared_rows():
                    return self.settled_list()
            else:
                self.keep_newest_rows(_any(weighty))
        if total > _SMALL_QUERY_PARTS * self.part_rows and (self.gate or self.start_from_most_of_the_score(total)):
            rows = self.rank_more_until_settled(total)
            if rows is not None:
                return rows
        if self.ranked_words != self.by_size or self.floor:  # Otherwise the first step ranked them all.
            self.gate = list(self.by_size)
            self.deep_enough(self.rank_gate)
        return self.settled_list()

    # Counting.

    def is_light(self, term: str) -> bool:
        """Whether FTS5 gives this word ``_MIN_IDF`` for a weight."""
        return 2 * self.sizes[term] >= self.index_rows

    def weighty(self) -> list[str]:
        """The words that decide the ranking, as often as the query repeats them."""
        return [term for term in self.terms if self.sizes[term] and not self.is_light(term)]

    def count_up_to_one_part(self) -> None:
        for term in dict.fromkeys(self.terms):
            self.sizes[term], last = self.index.first(term, self.part_rows + 1)
            if self.sizes[term] > self.part_rows:
                self.unfinished[term] = last
        self.sort_by_size()

    def finish_counts(self) -> None:
        for term, last in self.unfinished.items():
            # From half of the rows on, the exact number no longer matters. Go as far as that should take.
            per_match = last / self.sizes[term]
            to = last + int(1.05 * per_match * (self.index_rows / 2 - self.sizes[term])) + 1
            if not self.is_light(term):
                self.sizes[term] += self.index.count(term, last, to)
            if not self.is_light(term):
                self.sizes[term] += self.index.count(term, to, None)
        self.unfinished.clear()
        self.sort_by_size()

    def sort_by_size(self) -> None:
        words = [term for term in self.sizes if self.sizes[term] and not self.is_light(term)]
        self.by_size = sorted(words, key=self.sizes.__getitem__)

    # Choosing what to rank.

    def pick_rare_words(self) -> None:
        room = self.part_rows
        for term in self.by_size:
            room -= self.sizes[term]
            if room < 0:
                break
            self.gate.append(term)

    def start_from_most_of_the_score(self, total: int) -> bool:
        ceiling = _score_ceiling(self.weighty(), self.sizes, self.index_rows)
        while self.left_out_ceiling() > _LEFT_OUT_SHARE * ceiling:
            self.gate.append(self.by_size[len(self.gate)])
        if 2 * self.gate_rows() < total:
            return True
        self.gate.clear()
        return False

    def gate_rows(self) -> int:
        return sum(self.sizes[term] for term in self.gate)

    def gated(self) -> str:
        return _any([term for term in self.terms if term in self.gate])  # Repeats too: each one adds to a score.

    def left_out(self) -> list[str]:
        return [term for term in self.weighty() if term not in self.gate]

    def left_out_ceiling(self) -> float:
        return _score_ceiling(self.left_out(), self.sizes, self.index_rows)

    def light_ceiling(self) -> float:
        """What the words that weigh next to nothing can still add to a score."""
        return _MAX_TERM_WEIGHT * _MIN_IDF * sum(self.is_light(term) for term in self.terms)

    # Ranking.

    def rank(self, steps: list[str], low: int | None = None) -> None:
        """Rank the rows of each step. A row in several steps keeps its best score, the one with most words."""
        self.floor = 0.0
        self.ranks = {}
        self.ranked_words = list(self.gate)
        for match in steps:
            ranked = self.index.rank(match, low, self.depth)
            for rank, rowid in ranked:
                self.ranks[rowid] = min(rank, self.ranks.get(rowid, 0.0))
            if len(ranked) == self.depth:
                self.floor = min(self.floor, ranked[-1][0])

    def rank_gate(self) -> None:
        """Rank every row holding a gate word."""
        steps = [self.gated()]  # Leaves the other words out of the scores.
        rest = self.left_out()
        if rest:  # Scores on all the words, but this has to read the common ones.
            steps.insert(0, f"{self.gated()} AND {_any(rest)}")
        self.rank(steps)

    def rank_more_until_settled(self, total: int) -> list[Row] | None:
        """Rank just the words that could lift a row into the list. None if ranking them all is no dearer."""
        while True:
            rows = self.deep_enough(self.rank_gate)
            if len(rows) < self.limit:
                return None
            last, before = -rows[self.limit - 1][1], len(self.gate)
            while self.left_out() and last * (1 - _NOISE) <= self.left_out_ceiling() + self.margin:
                self.gate.append(self.by_size[len(self.gate)])
            if len(self.gate) == before:
                return self.settled_list()
            if 2 * self.gate_rows() >= total:
                return None

    def deep_enough(self, rank: Callable[[], None]) -> list[Row]:
        """Rank, and rank again further down if the filters drop most of the notes."""
        for self.depth in _DEPTHS:
            rank()
            try:
                return self.keep_best()
            except _TooManyTies:
                raise
            except _TooDeep:
                kept = sum(row is not None for row in self.found.values())
                if self.depth == _DEPTHS[-1] or 2 * self.limit * len(self.found) > kept * _DEPTHS[-1]:
                    raise
        raise AssertionError("unreachable")

    def keep_shared_rows(self) -> bool:
        """Outside the overlap a row can score on only one side of the AND."""
        first = [term for term in self.terms if term == self.by_size[0]]
        rest = [term for term in self.weighty() if term != first[0]]
        self.rank([f"{_any(first)} AND {_any(rest)}"])
        try:
            rows = self.keep_best()
        except _TooDeep:
            return False
        ceiling = max(_score_ceiling(side, self.sizes, self.index_rows) for side in (first, rest))
        return len(rows) >= self.limit and -rows[self.limit - 1][1] * (1 - _NOISE) > ceiling + self.margin

    def keep_newest_rows(self, match: str) -> None:
        """No word is rare enough to start from, so the newest rows are the safe part."""
        self.rank([match], self.index.edge(match, self.part_rows))
        self.keep_what_passes()

    def keep_what_passes(self) -> None:
        try:
            self.keep_best()
        except _TooDeep:
            pass  # A later statement looks further down.

    # Reading notes and settling the order.

    def keep_best(self) -> list[Row]:
        """The best notes so far, plus every note that the words ranked without could still lift among them."""
        rows: list[Row] = []
        order = sorted((rank, rowid) for rowid, rank in self.ranks.items())
        if self.floor:
            order = [(rank, rowid) for rank, rowid in order if rank <= self.floor]
        reach, size = 0.0, self.limit + 1
        for start in range(0, len(order), size):
            batch = order[start : start + size]
            if len(rows) >= self.limit and (self.exact or batch[0][0] > reach):
                break
            missing = [rowid for _, rowid in batch if rowid not in self.found]
            if missing:
                try:
                    notes = self.index.notes(missing, not self.best and start == 0)
                except ClockStopped:
                    self.keep_partial(rows)
                    raise
                self.found.update((rowid, notes.get(rowid)) for rowid in missing)
            for rank, rowid in batch:
                note = self.found[rowid]
                if note is None:
                    continue
                if len(rows) >= self.limit and rank > reach:
                    break
                rows.append((note[0], rank, *note[2:], rowid))
                if len(rows) == self.limit:
                    reach = rank * (1 - _NOISE) + self.margin
        else:
            too_few = len(rows) < self.limit
            if self.floor and (too_few or (reach >= self.floor and not self.exact)):
                self.keep_partial(rows)
                raise _TooDeep if too_few else _TooManyTies
        self.best = rows[: self.limit]
        return rows

    def keep_partial(self, rows: list[Row]) -> None:
        """Prefer more passing notes, then better scores, breaking ties by older row."""
        partial = rows[: self.limit]

        def quality(notes):
            return len(notes), [(-row[1], -row[-1]) for row in notes]

        if quality(partial) > quality(self.best):
            self.best = partial

    def settled_list(self) -> list[Row]:
        """The list with each run of nearly equal rows put in the order of their exact scores."""
        rows = self.keep_best()
        if self.margin and (len(rows) < self.limit or -rows[self.limit - 1][1] <= self.margin):
            return self.run_whole()  # Rows that hold nothing but words of almost no weight belong in the list too.
        near: set[int] = set()
        if self.left_out() or len(self.weighty()) < len(self.terms):  # Otherwise one statement held every word.
            for place in range(1, len(rows)):
                before, rank = rows[place - 1][1], rows[place][1]
                if rank * (1 + _NOISE) <= before * (1 - _NOISE) + self.margin:
                    near |= {place - 1, place}
        if near:
            exact = self.exact_ranks({rows[place][-1]: rows[place][1] for place in near})
            for place in near:
                rows[place] = (rows[place][0], exact[rows[place][-1]], *rows[place][2:])
            rows.sort(key=lambda row: (row[1], row[-1]))
        self.best = rows[: self.limit]
        return self.best

    def exact_ranks(self, ranks: dict[int, float]) -> dict[int, float]:
        """These rows' ranks for the whole query, to the last bit."""
        rowids = list(ranks)
        rounding = _bm25_rounding(len(self.terms)) if len(rowids) <= _MAX_LOOKED_UP else None
        found = self.index.hits(self.whole, rowids) if rounding else None
        if found:
            weights = [_idf(self.sizes[term], self.index_rows) for term in self.terms]
            exact = {
                hits.rowid: _bm25(weights, hits, *rounding)
                for hits in found
                if hits.index_rows == self.index_rows and len(hits.counts) == len(weights)
            }
            # The words that were left out can only add to a score, and only so much. Anything else means
            # that this index does not score the way we think it does.
            if exact.keys() == ranks.keys() and all(
                rank * (1 + _NOISE) - self.margin * (1 + _NOISE) <= exact[rowid] <= rank * (1 - _NOISE)
                for rowid, rank in ranks.items()
            ):
                return exact
        return self.index.rescore(self.whole, rowids)


def rank_in_parts(
    terms: list[str], limit: int, part_rows: int, index: Index, *, splits: bool = True
) -> tuple[list[Row], bool]:
    """Return the best rows and whether that is the whole query's list.

    ``terms`` are FTS5 phrases joined by OR. A query of any other shape is passed as one term, with ``splits`` off.
    ``part_rows`` is the target number of matching rows in a part.
    Rows are (chunk_id, rank, ..., rowid).
    """
    ranking = _Ranking(terms, limit, part_rows, index, splits)
    try:
        return ranking.run(), True
    except ClockStopped:
        return ranking.best, False
