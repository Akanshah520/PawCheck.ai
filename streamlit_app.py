"""The Paw or Nah web app. Run:  streamlit run streamlit_app.py"""
import logging
import os
import re
import uuid

import psycopg
import streamlit as st
from dotenv import load_dotenv

from pawcheck.chat_log import save_turn
from pawcheck.orchestrator import HEADLINES, PawCheck
from pawcheck.understand import MAX_MESSAGE_LENGTH

log = logging.getLogger(__name__)
load_dotenv()

MAX_MESSAGES = 30  # per visit, so one person can't use up the free AI limit
EXAMPLES = [
    "Can my dog have biryani?",
    "Billi ko doodh de sakte hai?",
    "My dog just ate some raisins",
]
BOXES = {"safe": st.success, "limited": st.warning, "unknown": st.info, "avoid": st.error}


def connect():
    return psycopg.connect(os.environ["DATABASE_URL"], connect_timeout=15)


@st.cache_resource(show_spinner="Waking up Paw or Nah. The first visit can take a minute...")
def load_app():
    """Build the app once and share it. Each visitor still has a separate chat."""
    return PawCheck(connect)


def start_chat():
    if "chat_id" in st.session_state:
        load_app().graph.checkpointer.delete_thread(st.session_state.chat_id)
    st.session_state.chat_id = str(uuid.uuid4())
    st.session_state.turns = []


def as_markdown(text):
    """Tidy the links, keep our line breaks, and stop $ from turning into maths."""
    text = text.replace("$", r"\$")
    text = re.sub(r"Source: (https://\S+)", r"[Source](\1)", text)
    text = re.sub(r"\(([^(),]+), (https://[^\s)]+)\)", r"([\1](\2))", text)
    text = re.sub(r"(?m)^(- .*)\n(?!- )", r"\1\n\n", text)  # end the list before normal text
    return text.replace("\n", "  \n")


def show_reply(turn):
    """Show each answer under a box coloured by its verdict."""
    if turn["reply"].startswith("CALL A VET NOW"):
        st.error(as_markdown(turn["reply"]), icon="🚨")
        return
    for section in turn["reply"].split("\n\n"):
        first, _, rest = section.partition("\n")
        verdict = next((v for v, text in HEADLINES.items() if first.startswith(text)), None)
        if verdict:
            BOXES[verdict](f"**{as_markdown(first)}**")
            st.markdown(as_markdown(rest))
        else:
            st.markdown(as_markdown(section))


def show_details(turn):
    """Let curious people see who did what."""
    with st.expander("How did Paw or Nah work this out?"):
        reader = "The AI" if turn["used_ai"] else "Keyword matching (the AI was unavailable)"
        st.markdown(f"**Read your message:** {reader}")
        notes = turn["notes"]
        if notes.get("ingredients"):
            foods = ", ".join(f"{food} ({form or 'form not known'})"
                              for food, form in notes["ingredients"].items())
            st.markdown(f"**Understood:** {as_markdown(foods)}")
        st.markdown("**Decided the verdict:** fixed rules and a sourced food database, not the AI")
        for correction in turn["corrections"]:
            st.markdown(f"**Safety guard stepped in:** {as_markdown(correction)}")


def answer(message):
    """Return what to show for one message."""
    state = load_app().ask(message, st.session_state.chat_id)
    save_turn(connect, st.session_state.chat_id, message, state)
    keys = ("reply", "used_ai", "notes", "corrections")
    return {"message": message, **{key: state[key] for key in keys}}


st.set_page_config(page_title="Paw or Nah", page_icon="🐾")
if "chat_id" not in st.session_state:
    start_chat()

with st.sidebar:
    st.button("Start a new chat", on_click=start_chat, width="stretch")
    st.markdown(
        "**How it works**\n"
        "1. An AI reads your question\n"
        "2. It asks about hidden ingredients\n"
        "3. Fixed rules decide, using sourced food data\n\n"
        "No trusted source means the answer is **unknown**, never **safe**."
    )
    st.caption("Your messages are sent to Groq, which runs the AI.")
    st.markdown("[Code on GitHub](https://github.com/Akanshah520/paw-or-nah)")

st.title("🐾 Paw or Nah")
st.markdown("Can my cat or dog eat this? Ask about any food or dish, in English or Hinglish.")
st.caption("This is general information, not veterinary advice. If your pet is unwell or has eaten "
           "something risky, call a vet now.")
st.caption("Chats are saved to help improve Paw or Nah. Please don't include personal details.")

for turn in st.session_state.turns:
    st.chat_message("user").markdown(as_markdown(turn["message"]))
    with st.chat_message("assistant", avatar="🐾"):
        show_reply(turn)
        show_details(turn)

message = None
if not st.session_state.turns:
    for column, example in zip(st.columns(len(EXAMPLES)), EXAMPLES):
        if column.button(example, width="stretch"):
            message = example

full = len(st.session_state.turns) >= MAX_MESSAGES
if full:
    st.info("That's the limit for one chat. Start a new chat from the sidebar.")
typed = st.chat_input("Can my dog have...", max_chars=MAX_MESSAGE_LENGTH, disabled=full)
message = typed or message

if message:
    st.chat_message("user").markdown(as_markdown(message))
    try:
        with st.spinner("Checking..."):
            st.session_state.turns.append(answer(message))
    except (psycopg.Error, KeyError):
        log.exception("Could not answer")
        st.error("Paw or Nah can't reach its food database right now. Please try again in a "
                 "minute. If this is urgent, call a vet.")
    else:
        st.rerun()
