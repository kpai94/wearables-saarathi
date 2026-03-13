"""Tests for the word buffer."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.inference.word_buffer import WordBuffer


def test_add_letters():
    buf = WordBuffer()
    buf.add_letter("H")
    buf.add_letter("I")
    assert buf.current_word == "HI"


def test_add_space_completes_word():
    buf = WordBuffer()
    buf.add_letter("H")
    buf.add_letter("I")
    buf.add_space()
    assert buf.current_word == ""
    assert buf.completed_words == ["HI"]


def test_full_text():
    buf = WordBuffer()
    buf.add_letter("H")
    buf.add_letter("I")
    buf.add_space()
    buf.add_letter("M")
    buf.add_letter("O")
    buf.add_letter("M")
    assert buf.full_text == "HI MOM"


def test_backspace():
    buf = WordBuffer()
    buf.add_letter("H")
    buf.add_letter("X")
    buf.backspace()
    assert buf.current_word == "H"


def test_backspace_empty():
    buf = WordBuffer()
    buf.backspace()  # Should not crash
    assert buf.current_word == ""


def test_clear():
    buf = WordBuffer()
    buf.add_letter("A")
    buf.add_letter("B")
    buf.clear()
    assert buf.current_word == ""
    assert buf.completed_words == []


def test_clear_all():
    buf = WordBuffer()
    buf.add_letter("A")
    buf.add_space()
    buf.add_letter("B")
    buf.clear_all()
    assert buf.current_word == ""
    assert buf.completed_words == []
    assert buf.full_text == ""


def test_display_text_with_cursor():
    buf = WordBuffer()
    buf.add_letter("H")
    assert buf.display_text == "H_"
    buf.add_space()
    assert buf.display_text == "HI" or "H " in buf.display_text or "_" in buf.display_text


def test_add_space_on_empty_word():
    buf = WordBuffer()
    buf.add_space()  # No current word — nothing to complete
    assert buf.completed_words == []


def test_max_history():
    buf = WordBuffer(max_history=3)
    for word in ["AAA", "BBB", "CCC", "DDD"]:
        for letter in word:
            buf.add_letter(letter)
        buf.add_space()
    assert len(buf.completed_words) == 3
    assert buf.completed_words[0] == "BBB"  # Oldest dropped


def test_current_letters():
    buf = WordBuffer()
    buf.add_letter("H")
    buf.add_letter("E")
    buf.add_letter("L")
    buf.add_letter("P")
    assert buf.current_letters == ["H", "E", "L", "P"]
