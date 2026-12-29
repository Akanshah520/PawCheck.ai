"""Tests for saving chats. The database is replaced by a stand-in."""
import logging

import psycopg

from pawcheck.chat_log import hide_contacts, save_turn

STATE = {"reply": "AVOID", "verdict": "avoid", "used_ai": True, "corrections": [],
         "notes": {"ingredients": {"onion": None}}}


class FakeConnection:
    def __init__(self):
        self.saved = []

    def __enter__(self):
        return self

    def __exit__(self, *error):
        return False

    def execute(self, query, values):
        self.saved.append(values)


def test_a_turn_is_saved_with_its_chat():
    conn = FakeConnection()
    save_turn(lambda: conn, "chat-1", "can my cat have onion", STATE)
    assert conn.saved[0][:5] == ("chat-1", "can my cat have onion", "AVOID", "avoid", True)


def test_a_question_has_no_verdict():
    conn = FakeConnection()
    state = {key: value for key, value in STATE.items() if key != "verdict"}
    save_turn(lambda: conn, "chat-1", "biryani", state)
    assert conn.saved[0][3] is None


def test_emails_and_phone_numbers_are_hidden():
    assert hide_contacts("mail me a.b@site.co.in or +91 98765-43210") == "mail me [email] or [phone]"
    assert hide_contacts({"dish": ["9876543210"]}) == {"dish": ["[phone]"]}


def test_normal_numbers_are_kept():
    text = "7 kg dog ate 25 g of onion 3 hours ago, on 29-12-2026"
    assert hide_contacts(text) == text


def test_a_failed_save_does_not_stop_the_answer(caplog):
    def broken():
        raise psycopg.OperationalError("password=hunter2")

    with caplog.at_level(logging.WARNING):
        save_turn(broken, "chat-1", "my secret message", STATE)
    assert "Could not save" in caplog.text
    assert "hunter2" not in caplog.text and "secret" not in caplog.text
