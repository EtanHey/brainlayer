"""Rank a full-text query inside one tag, starting from the notes that hold both.

Filtering by tag after ranking makes a common word with a rare tag read nearly every note that holds the
word, best first, to find the few with the tag. The text index covers the tags column too, so it can name
the rows that hold the query and the tag's words by itself. Only those are scored, and notes are read in
rank order until the list is full. The caller's own tag condition still decides which notes count.

Scores come from the caller's query alone, so ids, order and ties equal those of one ranked statement.
"""

from __future__ import annotations

import heapq
import json
import unicodedata
from typing import Callable

from .fts_parts import ClockStopped

# Notes read at once, as a multiple of the list's length. Other filters may still drop some of them.
_FIRST_BATCH = 4
_BATCH_GROWTH = 4

Row = tuple


def index_supports_tags(create_sql: str | None) -> bool:
    """Whether this text index can look a tag up. A trigram index cannot see tags under three characters."""
    sql = (create_sql or "").lower()
    return "tags" in sql and "trigram" not in sql


def tag_match(tag: str) -> str | None:
    """An FTS5 expression that every row with this tag matches, and some others. None if there is none.

    The index holds the tags as JSON text, where a letter outside ASCII is written as itself or as \\uXXXX.
    """
    # Unicode 3.2 letters and digits are token characters in every FTS5. A tag without one, such as an
    # emoji, leaves no word in the index.
    if "\0" in tag or not any(unicodedata.ucd_3_2_0.category(char)[0] in "LN" for char in tag):
        return None
    forms = dict.fromkeys(json.dumps(tag, ensure_ascii=ascii_only)[1:-1] for ascii_only in (False, True))
    return "{tags} : (" + " OR ".join('"' + form.replace('"', '""') + '"' for form in forms) + ")"


def rank_tagged(
    limit: int,
    max_rows: int,
    *,
    matches: Callable[[int], list[int]],
    scores: Callable[[list[int]], list[tuple[float, int]]],
    notes: Callable[[list[int]], dict[int, Row]],
) -> tuple[list[Row], bool] | None:
    """The best rows and whether that is the whole list, or None if more than ``max_rows`` rows match.

    ``matches(n)`` gives up to n rowids that hold the query and the tag's words.
    ``scores(rowids)`` gives (rank, rowid) for each, lower is better.
    ``notes(rowids)`` reads the rows that pass every filter, by rowid.
    Each callable raises ClockStopped when time runs out. Rows found before that are the top of the ranking.
    """
    best: list[Row] = []
    try:
        rowids = matches(max_rows + 1)
        if len(rowids) > max_rows:
            return None
        ranked = scores(rowids) if rowids else []
        heapq.heapify(ranked)  # Equal scores go to the older row, as in FTS5.
        size = _FIRST_BATCH * limit
        while ranked and len(best) < limit:
            batch = [heapq.heappop(ranked)[1] for _ in range(min(size, len(ranked)))]
            found = notes(batch)
            best.extend(found[rowid] for rowid in batch if rowid in found)
            size *= _BATCH_GROWTH
    except ClockStopped:
        return best[:limit], False
    return best[:limit], True
