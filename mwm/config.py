"""YAML configs as argparse defaults.

A config file is a flat YAML mapping whose keys are argparse destination names.
Values from the file become parser defaults, so explicit CLI flags still win.
"""

from __future__ import annotations

import argparse
from typing import Sequence

import yaml


def parse_args(parser: argparse.ArgumentParser, argv: Sequence[str] | None = None,
               *, allow_unknown: bool = False) -> argparse.Namespace | tuple[argparse.Namespace, list[str]]:
    """Parse arguments with YAML defaults overridden by explicit CLI flags.

    With `allow_unknown=True`, return `(args, unknown_flags)` instead of rejecting unknown CLI flags.
    """
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config")
    known, _ = pre.parse_known_args(argv)
    parser.add_argument("--config", help="YAML file with default values for any flag.")
    if known.config:
        with open(known.config, "r", encoding="utf-8") as f:
            values = yaml.safe_load(f) or {}
        dests = {action.dest for action in parser._actions}
        unknown = sorted(set(values) - dests)
        if unknown:
            parser.error(f"unknown keys in {known.config}: {', '.join(unknown)}")
        parser.set_defaults(**values)
        for action in parser._actions:
            if action.dest in values:
                action.required = False
    if allow_unknown:
        return parser.parse_known_args(argv)
    return parser.parse_args(argv)


def as_list(value) -> list[str]:
    """YAML list, comma-separated string or single value -> list of non-empty, stripped strings (None -> [])."""
    if value is None:
        return []
    if isinstance(value, str):
        items = value.split(",")
    else:
        items = value if isinstance(value, (list, tuple)) else [value]
    return [str(v).strip() for v in items if str(v).strip()]
