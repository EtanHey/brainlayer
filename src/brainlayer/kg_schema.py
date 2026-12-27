"""Shared KG schema text. SQLite retains the view body's whitespace verbatim."""

KG_CURRENT_FACTS_SQL = """
            CREATE VIEW IF NOT EXISTS kg_current_facts AS
            SELECT * FROM kg_relations
            WHERE (valid_from IS NULL OR julianday(valid_from) <= julianday('now'))
              AND (valid_until IS NULL OR julianday(valid_until) >= julianday('now'))
              AND expired_at IS NULL
        """
