#!/usr/bin/env python3
"""Compatibility entry point; prefer ger_linux.py replay."""
import sys

sys.dont_write_bytecode = True

from pp_manager.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["replay", *sys.argv[1:]]))
