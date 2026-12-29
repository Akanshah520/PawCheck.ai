"""Save each question and answer from the web app in Postgres (table: db/chat_log.sql)."""
import logging
import re

import psycopg
from psycopg.types.json import Jsonb

log = logging.getLogger(__name__)
EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
PHONE = re.compile(r"\+?\d(?:[\s().-]*\d){9,14}")


def hide_contacts(value):
    """Replace emails and phone numbers, in text or anywhere inside lists and dicts."""
    if isinstance(value, str):
        return PHONE.sub("[phone]", EMAIL.sub("[email]", value))
    if isinstance(value, list):
        return [hide_contacts(item) for item in value]
    if isinstance(value, dict):
        return {hide_contacts(key): hide_contacts(item) for key, item in value.items()}
    return value


def save_turn(connect, chat_id, message, state):
    """Save one turn. A failed save is logged, and the person still gets their answer."""
    try:
        with connect() as conn:
            conn.execute(
                "INSERT INTO chat_log (chat_id, message, reply, verdict, used_ai, notes, corrections)"
                " VALUES (%s, %s, %s, %s, %s, %s, %s)",
                (chat_id, hide_contacts(message), hide_contacts(state["reply"]),
                 state.get("verdict"), state["used_ai"], Jsonb(hide_contacts(state["notes"])),
                 Jsonb(hide_contacts(state["corrections"]))),
            )
    except psycopg.Error as error:
        # Only the error type: the full text could contain the person's message.
        log.warning("Could not save a chat turn: %s", type(error).__name__)
