-- Same invented graph for the three native displays and Python's default card.
CREATE TABLE IF NOT EXISTS chunk_id_alias (
    old_chunk_id TEXT PRIMARY KEY, canonical_chunk_id TEXT NOT NULL, deprecated_at TEXT NOT NULL
);
INSERT INTO kg_entities(id, entity_type, name) VALUES
    ('p', 'person', 'Zephyrine'), ('q', 'company', 'Quillon'), ('gone', 'company', 'PastCo');
UPDATE kg_entities SET expired_at='2000-01-01' WHERE id='gone';
INSERT INTO chunks(id, content, source_file, metadata)
SELECT value, 'ordinary evidence', 'fixture', '{}' FROM json_each(
    '["current","replaced","private","merged","lost","hiddenOld","invalidOld","archived","aggregate","audit","checkpoint"]'
);
UPDATE chunks SET superseded_by='current' WHERE id IN ('replaced','merged','lost','hiddenOld','invalidOld');
UPDATE chunks SET source_class='desktop' WHERE id IN ('private','hiddenOld');
UPDATE chunks SET invalid_at='2000-01-01' WHERE id='invalidOld';
UPDATE chunks SET archived_at='2000-01-01' WHERE id='archived';
UPDATE chunks SET aggregated_into='current' WHERE id='aggregate';
UPDATE chunks SET tags='["audit"]' WHERE id='audit';
UPDATE chunks SET chunk_origin='precompact_checkpoint' WHERE id='checkpoint';
INSERT INTO chunk_id_alias VALUES ('merged','current','2000'), ('lost','private','2000'),
    ('hiddenOld','current','2000'), ('invalidOld','current','2000');
INSERT INTO kg_relations(id, source_id, target_id, relation_type, source_chunk_id, confidence)
SELECT id, 'p', 'q', 'omit_' || id, id, 1 FROM chunks
WHERE id IN ('replaced','private','lost','hiddenOld','invalidOld','archived','aggregate','audit','checkpoint');
INSERT INTO kg_relations(id, source_id, target_id, relation_type, source_chunk_id, confidence) VALUES
    ('ended','q','p','omit_ended',NULL,1), ('later','p','q','omit_later',NULL,1),
    ('expired','p','q','omit_expired',NULL,1), ('old','gone','p','omit_old',NULL,1),
    ('kept','q','p','show_kept','merged',0.5), ('none','p','q','show_none',NULL,0.5),
    ('direct','p','q','show_direct','current',0.5);
UPDATE kg_relations SET valid_until='2000-01-01' WHERE id='ended';
UPDATE kg_relations SET valid_from='2999-01-01' WHERE id='later';
UPDATE kg_relations SET expired_at='2000-01-01' WHERE id='expired';
