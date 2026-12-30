"""Run ``python -m onmysayso_books``."""

from __future__ import annotations

import sys

from onmysayso_books.books_cli import main

if __name__ == "__main__":
    sys.exit(main())
