# 🐾 Paw or Nah

Can my cat or dog eat this? Ask about human food, including Indian dishes, in English or Hinglish.

**[Try it here](https://paw-or-nah.streamlit.app)**. It may take a minute to wake up.

![Paw or Nah answering a question about onion for a dog and a cat](docs/screenshot.png)

**The problem:** the dangerous part of a dish is often hidden. "Biryani" doesn't tell you there's onion in it, and onion is poisonous to cats and dogs.

**The core rule:** AI reads the question, but it never decides what's safe. Fixed rules do. If no source supports an answer, the answer is "unknown", never "safe".

## How it works

```
your message
   -> understand   an LLM turns it into a strict form (pet, dish, ingredients)
   -> update       guards double-check the form against what you typed
   -> one of:
        emergency  "call a vet now", with no questions first
        ask        hidden ingredients or missing details, up to 2 rounds
        answer     rules pick the verdict, search explains why
```

| File | Job |
|---|---|
| `pawcheck/understand.py` | The LLM form, with keyword matching as a backup |
| `pawcheck/orchestrator.py` | The LangGraph flow, chat memory and guards |
| `pawcheck/chat_log.py` | Saves each question and answer, with emails and phone numbers removed |
| `pawcheck/safety.py` | The rules. The strictest ingredient decides the dish |
| `pawcheck/knowledge.py` | Semantic search over sourced notes, used only to explain |
| `pawcheck/urgency.py` | Says why calling a vet can't wait, with a source |
| `streamlit_app.py` | The web page |

**When the AI fails:** a backup model takes over, then keyword matching. The rules stay the same.

**The guards:** the LLM can add a worry but never remove one. If it misses a food, picks the wrong pet, overlooks an emergency or claims an ingredient isn't there, the code corrects it and shows the correction.

## Results

I ran 100 test chats three ways, with the same rules and food data each time. The expected answers were written before the run.

| Setup | Correct | Dangerous | Too cautious |
|---|---|---|---|
| Keyword matching only, no AI | 71 | 4 | 19 |
| AI with the guards off | 82 | 3 | 6 |
| **AI with the guards on (the real app)** | **92** | **0** | **6** |

"Dangerous" means the app called a risky food fine, or didn't tell someone to call a vet when their pet had already eaten it. "Too cautious" means it wouldn't approve a food that is fine.

| Where the questions came from | Correct |
|---|---|
| Real owners' questions found online, reworded | 25 of 25 |
| Written by me | 19 of 20 |
| Written by AI | 48 of 55 |

This was the first full run, before fixing anything it found. Zero in 100 doesn't mean the app can't make a dangerous mistake. The main model hit its free daily limit partway through, so the backup model gave 60 of the 172 AI answers.

**After fixes, same questions:** 99 correct and 0 dangerous. The app had been fixed for these questions by then, so 92 is the fairer score. The last miss asks what to feed a dog when there's no dog food, and the app can't suggest foods yet.

The questions are in [eval/cases.csv](eval/cases.csv). Every reply is saved, both from the [first run](eval/results_first_run.csv) and [after the fixes](eval/results.csv). To repeat it, run `scripts/evaluate_chats.py`. The AI's answers are saved, so a repeat run is free.

| Other checks | Result |
|---|---|
| Right passage ranked first, on held-out questions | 19 of 20 |
| Off-topic questions refused by the search | 4 of 4 |
| Automated tests | 227 passing |

## Run it

You need Python 3.13, a free [Neon](https://neon.com) Postgres database and a free [Groq](https://console.groq.com/keys) key.

```
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

Copy `.env.example` to `.env` and fill it in. Then load the data and start the app:

```
.venv\Scripts\python scripts\load_data.py
.venv\Scripts\python scripts\load_guidance.py
.venv\Scripts\python -m streamlit run streamlit_app.py
```

Run the tests with `.venv\Scripts\python -m pytest`.

## Known limits

- 144 foods. Some common ones, such as kheer, are missing, so they come out as "unknown".
- List questions, such as "which vegetables are safe?", are not supported yet.
- The verdicts link to published sources. I have checked 12 of the 58 poison entries against their pages by hand, starting with the doubtful ones, and am working through the rest.
- It relies on the LLM to suggest hidden ingredients, so it can miss some.
- This is general information, not veterinary advice.

Built with an AI coding assistant.
