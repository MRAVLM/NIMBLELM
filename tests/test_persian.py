import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nimblelm.persian import char_stats, has_persian, normalize


def test_normalize_arabic_to_persian():
    assert normalize("كتاب") == "کتاب"
    assert normalize("ي") == "ی"


def test_normalize_collapses_spaces():
    assert normalize("سلام   دنيا") == "سلام دنيا"


def test_has_persian():
    assert has_persian("سلام")
    assert not has_persian("hello")


def test_char_stats():
    s = char_stats("سلام hello")
    assert s["persian_chars"] == 4
    assert s["latin_chars"] == 5
