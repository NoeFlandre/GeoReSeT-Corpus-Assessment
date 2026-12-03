"""Characterisation of the command line: jobs on Grid'5000 call these commands.

The golden file lists every command with its options, defaults and handler. A
change to the command line fails here; an intended change regenerates it with
``GOLDEN_UPDATE=1 pytest tests/test_cli.py``.
"""

import argparse
import json

from georeset_corpus_assessment import cli
from test_golden import check_golden


def _describe(parser: argparse.ArgumentParser) -> dict:
    """Return each option of a parser, and each subcommand's, as plain data."""
    described: dict = {}
    for action in parser._actions:  # noqa: SLF001
        if isinstance(action, argparse._SubParsersAction):  # noqa: SLF001
            helps = {choice.dest: choice.help for choice in action._choices_actions}  # noqa: SLF001
            described["commands"] = {
                name: {"help": helps[name], **_describe(sub)}
                for name, sub in action.choices.items()
            }
        elif not isinstance(action, argparse._HelpAction):  # noqa: SLF001
            described[action.dest] = {
                "flags": action.option_strings,
                "required": action.required,
                "default": str(action.default),
                "type": getattr(action.type, "__name__", None),
                "choices": list(action.choices) if action.choices else None,
                "nargs": action.nargs,
                "help": action.help,
            }
    handler = parser.get_default("handler")
    if handler is not None:
        described["handler"] = handler.__name__
    return described


def test_command_line_is_unchanged() -> None:
    text = json.dumps(_describe(cli._build_parser()), indent=1, sort_keys=True)  # noqa: SLF001
    check_golden("cli.json", text + "\n")
