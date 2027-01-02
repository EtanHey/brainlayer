from types import SimpleNamespace

import pytest

from brainlayer.mcp import search_handler as handler


@pytest.fixture
def file_question(monkeypatch):
    edits = [
        {"session_id": sid, "project": "other" if sid == "foreign" else "demo", "action": "edit", "timestamp": "today"}
        for sid in ("foreign", "first", "first", "second", "third", "fourth", "fifth", "sixth")
    ]
    reads = []

    def context(sid):
        reads.append(sid)
        return {
            "session_id": sid,
            "project": "other" if sid == "second" else "demo",
            "branch": f"branch-{sid}",
            "plan_name": "repair",
            "started_at": "2026-12-31T09:30:45.123Z",
        }

    store = SimpleNamespace(
        get_file_timeline=lambda *a, **kw: edits,
        get_file_regression=lambda *a, **kw: {"timeline": edits, "last_success": None, "changes_after": []},
        get_session_context=context,
    )
    monkeypatch.setattr(handler, "_get_vector_store", lambda: store)
    monkeypatch.setattr(handler, "_normalize_project_name", lambda project: project)

    async def ask(query="app.py", **filters):
        async def notes(**kwargs):
            assert all(kwargs[key] == value for key, value in filters.items())
            return [handler._text_content("matching note")], {"results": []}

        monkeypatch.setattr(handler, "_search", notes)
        answer = await handler._brain_search(
            query=query, file_path="app.py", project="demo", consumer="worker", allow_helper_route=False, **filters
        )
        assert isinstance(answer, list)
        return "\n".join(part.text for part in answer)

    return ask, store, reads


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "filters", [{"tag": "bug"}, {"include_checkpoints": True}, {"importance_min": 7}, {"include_operational": True}]
)
async def test_filtered_file_context(file_question, filters):
    ask, _, reads = file_question
    text = await ask(**filters)
    assert "### Sessions That Touched This\n- first | branch-first | plan: repair | 2026-12-31T09:30:45\n" in text
    assert "branch-fifth" in text and "branch-sixth" not in text
    assert "foreign" not in text and "branch-second" not in text
    assert reads == ["first", "second", "third", "fourth", "fifth"]
    assert text.count("matching note") == 1


@pytest.mark.asyncio
async def test_filtered_regression_keeps_history_and_notes_on_context_error(file_question):
    ask, store, _ = file_question

    def fail(sid):
        raise RuntimeError("private error")

    store.get_session_context = fail
    text = await ask(query="what broke in app.py", tag="bug")
    assert "Regression Analysis" in text and "session: first" in text and "matching note" in text
    assert "Could not read file session details. Try again for the full answer." in text
    assert "private error" not in text
