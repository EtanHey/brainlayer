"""Rank a full-text query inside one tag, starting from the notes that hold both.

Filtering by tag after ranking makes a common word with a rare tag read nearly every note that holds the
word, best first, to find the few with the tag. For a short exact tag list the caller supplies its text
index rowids and scoring drops rows without the query. Otherwise the text index itself can name
the rows that hold the query and the tag's words. Only those are scored, and notes are read in
rank order until the list is full. The caller's own tag condition still decides which notes count.
A search with a date starts the same way, from the notes of a range that is not too long.

Scores come from the caller's query alone, so ids, order and ties equal those of one ranked statement.
"""

from __future__ import annotations

import heapq
import json
import re
import unicodedata
from typing import Callable

from .fts_parts import ClockStopped

# Notes read at once, as a multiple of the list's length. Other filters may still drop some of them.
_FIRST_BATCH = 4
_BATCH_GROWTH = 4
# JSON values that are no text and are written in another way than their tag: 1.50 is the tag "1.5", true is "1".
_MAY_NOT_BE_TEXT = re.compile(r"[01]|-?(\d+\.\d+(e[+-]\d+)?|Inf)|[\[{].*", re.DOTALL)
# At how many characters outside ASCII a change is looked for.
_MAX_CHANGES = 8

Row = tuple


def index_supports_tags(create_sql: str | None) -> bool:
    """Whether this text index can look a tag up. A trigram index cannot see tags under three characters."""
    sql = (create_sql or "").lower()
    return "tags" in sql and "trigram" not in sql


def _written(text: str, escaped: bool) -> str:
    """How JSON writers put this text between the quotes: letters outside ASCII as \\uXXXX, or as themselves."""
    return json.dumps(text, ensure_ascii=escaped)[1:-1]


def _quoted(phrase: str) -> str:
    return '"' + phrase.replace('"', '""') + '"'


def tag_match(tag: str) -> str | None:
    """An FTS5 expression that every row with this tag matches, and some others. None if there is none.

    The index holds the tags as JSON text, and JSON may write any character as itself or as \\uXXXX. So a
    row with the tag is one of these: written one way throughout; written with an escape for an ASCII
    character, which no usual writer does; or it changes from one way to the other at some character. Up
    to there it is written one way, so that much and the character are looked up, for each place.
    """
    # Unicode 3.2 letters and digits are token characters in every FTS5. A tag without one, such as an
    # emoji, leaves no word in the index.
    if "\0" in tag or not any(unicodedata.ucd_3_2_0.category(char)[0] in "LN" for char in tag):
        return None
    if _MAY_NOT_BE_TEXT.fullmatch(tag):
        return None
    changing = [place for place, char in enumerate(tag) if _written(char, True) != _written(char, False)]
    phrases = []
    for escaped in (False, True):
        for place in changing[1:_MAX_CHANGES]:
            phrases.append(_quoted(_written(tag[:place], escaped) + _written(tag[place], not escaped)) + " *")
        if len(changing) > _MAX_CHANGES:  # The start of a long tag stands for the rest.
            phrases.append(_quoted(_written(tag[: changing[_MAX_CHANGES]], escaped)) + " *")
        else:
            phrases.append(_quoted(_written(tag, escaped)))
    # An escape starts a word. Its first three digits are enough here, and few: "rare" needs u006 and u007.
    phrases += sorted({f'"u{ord(char):04x}'[:-1] + '" *' for char in tag if char.isascii()})
    return "{tags} : (" + " OR ".join(dict.fromkeys(phrases)) + ")"


def rank_tagged(
    limit: int,
    max_rows: int,
    *,
    matches: Callable[[int], list[int] | None],
    scores: Callable[[list[int]], list[tuple[float, int]]],
    notes: Callable[[list[int]], dict[int, Row]],
) -> tuple[list[Row], bool] | None:
    """The best rows and whether that is the whole list, or None if more than ``max_rows`` rows match.

    ``matches(n)`` gives up to n candidates from the exact tag, the dates, or the query and the tag's words.
    It gives None if it cannot name them, and then so does this function.
    ``scores(rowids)`` gives (rank, rowid) for each query match, lower is better.
    ``notes(rowids)`` reads the rows that pass every filter, by rowid.
    Each callable raises ClockStopped when time runs out. Rows found before that are the top of the ranking.
    """
    best: list[Row] = []
    try:
        rowids = matches(max_rows + 1)
        if rowids is None or len(rowids) > max_rows:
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
