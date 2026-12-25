-- Paste these into Neon's SQL Editor. The first two are done for you.

-- 1. Can a cat have pyaz?
SELECT f.name, s.form, s.verdict, s.reason, s.toxic_dose, src.url
FROM food_aliases a
JOIN foods f        ON f.food_key = a.food_key
JOIN food_safety s  ON s.food_key = f.food_key
LEFT JOIN sources src ON src.source_key = s.source_key   -- LEFT keeps "unknown" rows
WHERE a.alias = 'pyaz' AND s.species = 'cat';

-- 2. How complete is the data?
SELECT species, verdict, count(*) FROM food_safety GROUP BY 1, 2 ORDER BY 1, 2;

-- YOUR TURN. These three become the heart of the safety checker in step 2.

-- 3. Which foods are poison for dogs? Use verdict = 'avoid' AND hazard_type = 'poison'.
--    Why would verdict = 'avoid' alone be the wrong test for "call the vet now"?

-- 4. A dish has chicken (cooked), onion and haldi (powdered). Return one row per
--    ingredient for a dog, using form = the one given OR form = 'any'.

-- 5. Turn the answer to 4 into ONE verdict for the dish. The strictest wins:
--    avoid, then unknown, then limited, then safe. (Hint: CASE inside max().)
--    What should happen to an ingredient that is not in food_aliases at all?
