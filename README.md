# PawCheck.ai

Can my cat or dog eat this? PawCheck.ai checks human food, including Indian dishes, using vet-sourced rules.

**Status:** in progress

**Core rule:** if no trusted source supports an answer, the answer is "unknown", never "yes".

## Try it

```
python -m pawcheck cat "chicken:cooked, pyaz, haldi:powdered"
```

This answers **AVOID**, names the onion as the reason and links the source. Write each ingredient as `name:form`, or just `name` if you don't know how it was prepared.

## How it decides

1. Each ingredient is looked up by any of its names, so `pyaz` finds onion.
2. The strictest ingredient decides the dish: avoid, then unknown, then limited, then safe.
3. If the food, form or source is missing, the answer is "unknown". It never guesses.

No AI is involved in these decisions.

## Set up

1. Create a free Postgres database at [neon.com](https://neon.com).
2. Run `python -m venv .venv`, then `.venv\Scripts\python -m pip install -r requirements.txt`.
3. Copy `.env.example` to `.env` and add your connection string.
4. Run `.venv\Scripts\python scripts\load_data.py`, then `.venv\Scripts\python -m pytest`.

This is a learning project, not veterinary advice. The verdicts are still being checked by hand.
