"""Minimal PyInstaller entry point for the Geist CLI."""

import sys


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--geist-document-parser":
        from app.services.document_parser import main as parse_document

        parse_document(sys.argv[2])
    else:
        from app.cli import main

        raise SystemExit(main())
