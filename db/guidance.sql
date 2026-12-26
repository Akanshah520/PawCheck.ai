-- Stage 3: short passages of vet guidance that can be searched by meaning.
-- WARNING: running this file deletes and recreates the guidance table.
-- data/guidance.csv is the master copy.

CREATE EXTENSION IF NOT EXISTS vector;

DROP TABLE IF EXISTS guidance;

CREATE TABLE guidance (
    guidance_key text PRIMARY KEY,
    species      text NOT NULL CHECK (species IN ('dog', 'cat', 'both')),
    text         text NOT NULL,
    publisher    text NOT NULL,
    url          text NOT NULL,
    embedding    vector(384) NOT NULL   -- 384 numbers that capture the meaning
);
-- No index: with this few passages, checking every row is instant and exact.
