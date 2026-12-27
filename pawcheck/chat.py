"""Chat with Paw or Nah in the terminal:  python -m pawcheck.chat"""
import os
import uuid

import psycopg
from dotenv import load_dotenv

from pawcheck.orchestrator import PawCheck
from pawcheck.runlog import save_run


def main():
    load_dotenv()
    url = os.environ.get("DATABASE_URL")
    if not url:
        raise SystemExit("DATABASE_URL is missing. Check your .env file.")
    if not os.environ.get("GROQ_API_KEY"):
        print("No GROQ_API_KEY found, so I'll use keywords instead of AI.")

    app = PawCheck(lambda: psycopg.connect(url))
    chat_id = str(uuid.uuid4())
    print('Ask about a food or dish. Type "new" for a new chat or "quit" to stop.')
    print("Your messages are saved in eval/runs.csv.\n")
    while True:
        try:
            message = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if message.lower() == "quit":
            break
        if message.lower() == "new":
            chat_id = str(uuid.uuid4())
            print("Started a new chat.\n")
        elif message:
            state = app.ask(message, chat_id)
            print(f"\nPaw or Nah [{'AI' if state['used_ai'] else 'keywords'}]: {state['reply']}\n")
            for correction in state["corrections"]:
                print(f"  [guard] {correction}")
            try:
                save_run(message, state, chat_id, source="chat")
            except PermissionError:
                print("  Not saved: close eval/runs.csv if it's open in Excel.")


if __name__ == "__main__":
    main()
