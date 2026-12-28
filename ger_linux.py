#!/usr/bin/env python3
"""Entry point for managing predator–prey experiments on Linux."""
import sys

sys.dont_write_bytecode = True

from pp_manager.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
