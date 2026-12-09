import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nimblelm.cli import build_parser


def test_parser_hardware():
    p = build_parser()
    args = p.parse_args(["hardware"])
    assert args.command == "hardware"


def test_parser_models_list():
    p = build_parser()
    args = p.parse_args(["models", "list"])
    assert args.action == "list"


def test_parser_normalize():
    p = build_parser()
    args = p.parse_args(["normalize", "سلام", "--stats"])
    assert args.text == "سلام"
