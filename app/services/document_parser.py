"""Short-lived local parser. Invoked with isolated Python by text_extraction.

Package this module beside text_extraction.py, with pypdf 7.4.2, openpyxl
3.1.5 and Python's zipfile / ElementTree. No Office, OCR or network service.
"""

import io
import json
import sys
import xml.etree.ElementTree as ET
import zipfile


MAX_EXPANDED = 32 * 1024 * 1024
MAX_PAGES = 200
MAX_TEXT = 50_000
WORD = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


class DocumentError(ValueError):
    """A bounded, user-facing reason extraction could not complete."""


class TextBuffer:
    def __init__(self):
        self.parts: list[str] = []
        self.length = 0

    def add(self, text: str) -> None:
        self.length += len(text)
        if self.length > MAX_TEXT:
            raise DocumentError("Too much text. Split the document into smaller files.")
        if text:
            self.parts.append(text)


def read_pdf(data: bytes, output: TextBuffer) -> None:
    from pypdf import PdfReader, apply_configuration

    if not data.startswith(b"%PDF-"):
        raise DocumentError("Invalid PDF. Export a new PDF and upload it again.")
    with apply_configuration(
        maximum_declared_stream_length=MAX_EXPANDED,
        stream_decoding_work_maximum_length=MAX_EXPANDED,
        array_based_stream_maximum_output_length=MAX_EXPANDED,
        zlib_maximum_output_length=MAX_EXPANDED,
        lzw_maximum_output_length=MAX_EXPANDED,
        jbig2_maximum_output_length=MAX_EXPANDED,
        run_length_maximum_output_length=MAX_EXPANDED,
        brotli_maximum_output_length=MAX_EXPANDED,
        ascii85_maximum_output_length=MAX_EXPANDED,
    ):
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            raise DocumentError("Protected PDF. Upload an unlocked copy.")
        if len(reader.pages) > MAX_PAGES:
            raise DocumentError("Too many pages. Split the PDF into files of at most 200 pages.")
        remaining = MAX_EXPANDED
        for number, page in enumerate(reader.pages):
            if number:
                output.add("\f")
            contents = page.get_contents()
            if contents is None:
                continue
            remaining -= len(contents.get_data())
            if remaining < 0:
                raise DocumentError("Expanded PDF is too large. Split it into smaller files.")
            output.add(page.extract_text())


def read_word(xml: bytes, output: TextBuffer) -> None:
    # OOXML uses UTF-8 or UTF-16. Refuse DTDs, including UTF-16 spellings.
    if b"<!DOCTYPE" in xml.replace(b"\x00", b""):
        raise DocumentError("Unsupported Word document. Export a standard DOCX.")
    events = ET.iterparse(io.BytesIO(xml), events=("start", "end"))
    if next(events)[1].tag != WORD + "document":
        raise DocumentError("Invalid Word document. Upload a DOCX export.")
    # Paragraphs also occur in table cells. Preserve text split across style runs.
    for event, node in events:
        if event != "end":
            continue
        if node.tag == WORD + "t":
            output.add(node.text or "")
        elif node.tag in (WORD + "p", WORD + "br", WORD + "tr"):
            output.add("\n")
        elif node.tag in (WORD + "tab", WORD + "tc"):
            output.add("\t")
        node.clear()


def read_workbook(data: bytes, output: TextBuffer) -> None:
    from openpyxl import load_workbook

    book = load_workbook(io.BytesIO(data), read_only=True, data_only=True, keep_links=False)
    try:
        for sheet in book:
            if (sheet.max_column or 0) > 16_384 or (sheet.max_row or 0) > 1_048_576:
                raise DocumentError("Invalid spreadsheet dimensions. Upload a valid XLSX export.")
            first = True
            for row in sheet.iter_rows(values_only=True):
                if not any(cell is not None for cell in row):
                    continue
                if first:
                    output.add(f"Sheet: {sheet.title}\n")
                    first = False
                output.add(" | ".join(str(cell) if cell is not None else "" for cell in row) + "\n")
    finally:
        book.close()


def read_office(data: bytes, kind: str, output: TextBuffer) -> None:
    if data.startswith(b"\xd0\xcf\x11\xe0"):
        raise DocumentError("Protected or legacy document. Upload an unlocked DOCX or XLSX.")
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        entries = archive.infolist()
        if len(entries) > 2048 or sum(entry.file_size for entry in entries) > MAX_EXPANDED:
            raise DocumentError("Expanded document is too large. Split it into smaller files.")
        if any(entry.flag_bits & 1 for entry in entries):
            raise DocumentError("Protected document. Upload an unlocked copy.")
        if any(
            entry.compress_type not in (zipfile.ZIP_DEFLATED, zipfile.ZIP_STORED)
            for entry in entries
        ):
            raise DocumentError("Unsupported compression. Export a standard Office document.")
        if kind == ".docx":
            read_word(archive.read("word/document.xml"), output)
        else:
            archive.getinfo("xl/workbook.xml")
            read_workbook(data, output)


def parse(data: bytes, kind: str) -> dict:
    output = TextBuffer()
    try:
        if not data:
            raise DocumentError("Empty document. Upload a file with text.")
        if kind == ".pdf":
            read_pdf(data, output)
        elif kind in (".docx", ".xlsx"):
            read_office(data, kind, output)
        else:
            raise DocumentError("Unsupported document type.")
        text = "".join(output.parts)
        if not text.strip():
            if kind == ".pdf":
                raise DocumentError("Needs text recognition. Upload a PDF with selectable text.")
            raise DocumentError("Empty document. Upload a file with text.")
        return {"success": True, "text": text}
    except DocumentError as exc:
        return {"success": False, "error": str(exc)}
    except Exception:
        # Do not echo content, paths, or untrusted parser diagnostics into the queue.
        return {"success": False, "error": "Cannot read document. Upload a valid, unlocked copy."}


def main(kind: str) -> None:
    print(json.dumps(parse(sys.stdin.buffer.read(), kind)))


if __name__ == "__main__":
    main(sys.argv[1])
