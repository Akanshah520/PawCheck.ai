-- Pet food safety database, step 1.
-- WARNING: running this file deletes and recreates these five tables.
-- The CSV files in data/ are the master copy, so nothing is lost.

DROP TABLE IF EXISTS food_nutrition, food_safety, food_aliases, foods, sources CASCADE;

-- Every page a verdict came from.
CREATE TABLE sources (
    source_key  text PRIMARY KEY,
    publisher   text NOT NULL,
    title       text NOT NULL,
    url         text NOT NULL UNIQUE,
    accessed_on date NOT NULL
);

-- One row per food.
CREATE TABLE foods (
    food_key  text PRIMARY KEY,
    name      text NOT NULL UNIQUE,
    category  text NOT NULL,
    diet_type text NOT NULL CHECK (diet_type IN ('veg', 'egg', 'non_veg'))
);

-- Every name a person might type. "pyaz" and "onion" lead to the same food.
-- The primary key means one name can never point to two foods.
CREATE TABLE food_aliases (
    alias    text PRIMARY KEY CHECK (alias = lower(trim(alias)) AND alias <> ''),
    food_key text NOT NULL REFERENCES foods,
    language text NOT NULL
);

-- The verdict: one row per food + species + form.
CREATE TABLE food_safety (
    food_key       text NOT NULL REFERENCES foods,
    species        text NOT NULL CHECK (species IN ('dog', 'cat')),
    form           text NOT NULL CHECK (form IN
                     ('any', 'raw', 'cooked', 'fried', 'canned', 'powdered', 'ripe', 'unripe')),
    verdict        text NOT NULL DEFAULT 'unknown'
                     CHECK (verdict IN ('safe', 'limited', 'avoid', 'unknown')),
    hazard_type    text CHECK (hazard_type IN
                     ('poison', 'choking_or_blockage', 'infection', 'digestive',
                      'high_fat', 'high_salt', 'other')),
    max_amount     text,
    toxic_dose     text,
    preparation    text,
    reason         text NOT NULL,
    source_key     text REFERENCES sources,
    -- true once a person has compared this row with its source page.
    -- It does not mean a vet approved it.
    source_checked boolean NOT NULL DEFAULT false,
    PRIMARY KEY (food_key, species, form),

    -- The guardrails. Postgres refuses any row that breaks one.
    CONSTRAINT verdict_needs_source  CHECK (verdict = 'unknown' OR source_key IS NOT NULL),
    CONSTRAINT avoid_needs_hazard    CHECK (verdict <> 'avoid' OR hazard_type IS NOT NULL),
    CONSTRAINT limited_needs_amount  CHECK (verdict <> 'limited' OR max_amount IS NOT NULL)
);

-- Nutrition per 100 g, from USDA FoodData Central. It never decides safety.
CREATE TABLE food_nutrition (
    food_key  text NOT NULL REFERENCES foods,
    form      text NOT NULL,
    basis     text NOT NULL DEFAULT 'per 100 g',
    kcal      numeric CHECK (kcal >= 0),
    protein_g numeric CHECK (protein_g >= 0),
    fat_g     numeric CHECK (fat_g >= 0),
    carbs_g   numeric CHECK (carbs_g >= 0),
    fibre_g   numeric CHECK (fibre_g >= 0),
    sodium_mg numeric CHECK (sodium_mg >= 0),
    fdc_id    integer NOT NULL,
    PRIMARY KEY (food_key, form)
);
