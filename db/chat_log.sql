-- Every question and answer from the web app, so we can see what to improve.
-- Safe to run twice. It never deletes chats, and load_data.py doesn't touch this table.
-- Run it once in the Neon SQL Editor, as the database owner.

CREATE TABLE IF NOT EXISTS chat_log (
    id          bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    chat_id     uuid NOT NULL,          -- random, the same for one whole chat
    asked_at    timestamptz NOT NULL DEFAULT now(),
    message     text NOT NULL,
    reply       text NOT NULL,
    verdict     text,                   -- empty when the reply was a question
    used_ai     boolean NOT NULL,       -- false means keyword matching
    notes       jsonb NOT NULL,         -- what the app understood
    corrections jsonb NOT NULL          -- what the safety guards fixed
);
CREATE INDEX IF NOT EXISTS chat_log_by_chat ON chat_log (chat_id, id);

-- The website may add chats, but it can't read, change or delete them.
REVOKE ALL ON chat_log FROM app_reader;
GRANT INSERT ON chat_log TO app_reader;
