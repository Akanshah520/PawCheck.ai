"""Tests for the web page. PawCheck itself is replaced by a stand-in, so no database is needed."""
from pathlib import Path

import psycopg
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import pawcheck.chat_log
import pawcheck.orchestrator

APP = str(Path(__file__).resolve().parent.parent / "streamlit_app.py")


class FakePawCheck:
    reply = "AVOID: please don't feed this. (onion, for a cat)\n- onion: AVOID. Bad."
    fails = False

    def __init__(self, connect):
        self.graph = self.checkpointer = self
        self.deleted = []

    def delete_thread(self, chat_id):
        self.deleted.append(chat_id)

    def ask(self, message, chat_id):
        if self.fails:
            raise psycopg.OperationalError("password=hunter2")
        return {"reply": self.reply, "used_ai": True, "corrections": ["food: AI missed onion"],
                "notes": {"ingredients": {"onion": None}}}


@pytest.fixture
def saved(monkeypatch):
    """Catch what would be saved, so tests never write to the real chat log."""
    turns = []
    monkeypatch.setattr(pawcheck.chat_log, "save_turn", lambda *turn: turns.append(turn))
    return turns


@pytest.fixture
def page(monkeypatch, saved):
    monkeypatch.setattr(pawcheck.orchestrator, "PawCheck", FakePawCheck)
    st.cache_resource.clear()
    yield AppTest.from_file(APP, default_timeout=30).run()
    st.cache_resource.clear()


def test_the_page_opens(page):
    assert not page.exception
    assert "Paw or Nah" in page.title[0].value


def test_avoid_is_shown_in_red(page):
    page.chat_input[0].set_value("can my cat have onion").run()
    assert not page.exception
    assert "AVOID" in page.error[0].value
    assert any("Safety guard stepped in" in m.value for m in page.markdown)


def test_both_pets_get_their_own_box(page, monkeypatch):
    monkeypatch.setattr(FakePawCheck, "reply", "SAFE as a small treat. (x, for a dog)\n- a\n\n"
                                               "AVOID: please don't feed this. (x, for a cat)\n- b")
    page.chat_input[0].set_value("x for both").run()
    assert len(page.success) == 1 and len(page.error) == 1


def test_links_are_short(page, monkeypatch):
    monkeypatch.setattr(FakePawCheck, "reply", "- onion: AVOID. Source: https://a.org/x\n"
                                               "Why: bad. (Merck Manual, https://a.org/y)")
    page.chat_input[0].set_value("onion").run()
    text = " ".join(m.value for m in page.markdown)
    assert "[Source](https://a.org/x)" in text
    assert "[Merck Manual](https://a.org/y)" in text


def test_an_example_button_asks_the_question(page):
    page.main.button[0].click().run()
    assert "biryani" in page.session_state.turns[0]["message"]


def test_every_turn_is_saved_under_its_chat(page, saved):
    page.chat_input[0].set_value("can my cat have onion").run()
    page.chat_input[0].set_value("and garlic?").run()
    assert [turn[2] for turn in saved] == ["can my cat have onion", "and garlic?"]
    assert {turn[1] for turn in saved} == {page.session_state.chat_id}


def test_visitors_are_told_that_chats_are_saved(page):
    assert any("Chats are saved" in caption.value for caption in page.main.caption)


def test_new_chat_clears_everything(page):
    page.chat_input[0].set_value("can my cat have onion").run()
    old = page.session_state.chat_id
    page.sidebar.button[0].click().run()
    assert page.session_state.turns == []
    assert page.session_state.chat_id != old


def test_a_database_error_never_shows_secrets(page, monkeypatch):
    monkeypatch.setattr(FakePawCheck, "fails", True)
    page.chat_input[0].set_value("can my cat have onion").run()
    assert not page.exception
    assert "try again" in page.error[0].value
    assert "hunter2" not in str([e.value for e in page.error])


def test_an_emergency_shows_a_short_source_link(page, monkeypatch):
    monkeypatch.setattr(FakePawCheck, "reply", "CALL A VET NOW. Do not wait.\nWhy it can't wait: "
                                               "x. (Cornell Riney Canine Health Center, https://a.org/z)")
    page.chat_input[0].set_value("my dog ate raisins").run()
    assert "[Cornell Riney Canine Health Center](https://a.org/z)" in page.error[0].value
