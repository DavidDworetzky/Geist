"""Deterministic text extraction without a document runtime or embedded resources."""

from __future__ import annotations

import re
import unicodedata
from html.parser import HTMLParser


MAX_TEXT_CHARS = 24_000
_IGNORED = {
    "script",
    "style",
    "template",
    "head",
    "title",
    "noscript",
    "svg",
    "canvas",
    "object",
    "iframe",
    "audio",
    "video",
}
_BLOCK = {
    "address",
    "article",
    "aside",
    "blockquote",
    "br",
    "div",
    "dl",
    "dt",
    "dd",
    "figure",
    "figcaption",
    "footer",
    "form",
    "header",
    "hr",
    "li",
    "main",
    "nav",
    "ol",
    "p",
    "pre",
    "section",
    "table",
    "td",
    "th",
    "tr",
    "ul",
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
}
_VOID = {
    "area",
    "base",
    "br",
    "col",
    "embed",
    "hr",
    "img",
    "input",
    "link",
    "meta",
    "param",
    "source",
    "track",
    "wbr",
}
_HIDDEN = re.compile(r"(?:^|;)\s*(?:display\s*:\s*none|visibility\s*:\s*hidden)\b", re.I)
_CHARSETS = {
    "utf-8": "utf-8-sig",
    "utf8": "utf-8-sig",
    "us-ascii": "ascii",
    "ascii": "ascii",
    "iso-8859-1": "iso-8859-1",
    "windows-1252": "cp1252",
}


def _hidden(attrs: list[tuple[str, str | None]]) -> bool:
    attributes = dict(attrs)
    return (
        "hidden" in attributes
        or (attributes.get("aria-hidden") or "").lower() == "true"
        or bool(_HIDDEN.search(attributes.get("style") or ""))
    )


class _TextParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.pieces: list[str] = []
        self.hidden: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag not in _VOID and (tag in _IGNORED or _hidden(attrs) or self.hidden):
            self.hidden.append(tag)
        elif not self.hidden and tag in _BLOCK:
            self.pieces.append(" ")

    def handle_endtag(self, tag: str) -> None:
        if self.hidden:
            if tag == self.hidden[-1]:
                self.hidden.pop()
        elif tag in _BLOCK:
            self.pieces.append(" ")

    def handle_data(self, data: str) -> None:
        if not self.hidden:
            self.pieces.append(data)


def page_text(data: bytes, media_type: str, charset: str | None) -> str:
    encoding = _CHARSETS.get((charset or "utf-8").lower())
    if encoding is None:
        raise ValueError("The page uses an unsupported character encoding.")
    try:
        text = data.decode(encoding)
    except UnicodeError:
        raise ValueError("The page contains invalid text.") from None
    if "\0" in text:
        raise ValueError("The page contains invalid text.")
    if media_type != "text/plain":
        parser = _TextParser()
        try:
            parser.feed(text)
            parser.close()
        except (ValueError, AssertionError):
            raise ValueError("The page contains invalid HTML.") from None
        text = "".join(parser.pieces)
    text = unicodedata.normalize("NFC", " ".join(text.split()))
    if not text:
        raise ValueError("No readable text found. Pages that require scripts are unsupported.")
    if len(text) > MAX_TEXT_CHARS:
        raise ValueError("Page exceeds the 24,000 character text limit.")
    return text
