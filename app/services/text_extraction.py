import csv
import io
import json
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import chardet


class TextExtractionService:
    """Service for extracting text content from various file types"""

    @staticmethod
    def extract_text_from_file(file_data: bytes, mime_type: str, filename: str) -> dict[str, Any]:
        """
        Extract text from file based on MIME type and filename
        Returns dict with 'success' bool, 'text' content, and 'error' if any
        """
        try:
            # Get file extension
            file_ext = None
            if '.' in filename:
                file_ext = '.' + filename.rsplit('.', 1)[1].lower()

            if file_ext in (".docx", ".pdf", ".xlsx"):
                return TextExtractionService._extract_document(file_data, file_ext)
            if file_ext in (".xls", ".doc", ".ppt", ".pptx", ".rtf", ".odt", ".ods", ".odp"):
                return {"success": False, "error": "Unsupported format. Export to DOCX, XLSX or PDF."}
            if mime_type == "application/pdf":
                return TextExtractionService._extract_document(file_data, ".pdf")
            if mime_type == "application/vnd.openxmlformats-officedocument.wordprocessingml.document":
                return TextExtractionService._extract_document(file_data, ".docx")

            # Route to appropriate extraction method
            if mime_type.startswith('text/') or file_ext in ['.txt', '.md']:
                return TextExtractionService._extract_from_text(file_data)
            elif mime_type in ['application/vnd.openxmlformats-officedocument.spreadsheetml.sheet', 'application/vnd.ms-excel'] or file_ext in ['.xlsx', '.xls']:
                return TextExtractionService._extract_document(file_data, ".xlsx")
            elif mime_type == 'text/csv' or file_ext == '.csv':
                return TextExtractionService._extract_from_csv(file_data)
            elif mime_type == 'application/json' or file_ext == '.json':
                return TextExtractionService._extract_from_json(file_data)
            elif mime_type in ['application/xml', 'text/xml'] or file_ext == '.xml':
                return TextExtractionService._extract_from_xml(file_data)
            else:
                return {
                    'success': False,
                    'error': f'Text extraction not supported for file type: {mime_type}'
                }

        except Exception as e:
            return {
                'success': False,
                'error': f'Text extraction failed: {str(e)}'
            }

    @staticmethod
    def _extract_from_text(file_data: bytes) -> dict[str, Any]:
        """Extract text from plain text files with encoding detection"""
        # Detect encoding
        detected = chardet.detect(file_data)
        encoding = detected.get('encoding') or 'utf-8'

        try:
            text = file_data.decode(encoding)
            return {'success': True, 'text': text}
        except UnicodeDecodeError:
            # Fallback to utf-8 with error handling
            try:
                text = file_data.decode('utf-8', errors='replace')
                return {'success': True, 'text': text}
            except Exception as e:
                return {'success': False, 'error': f'Failed to decode text: {str(e)}'}

    @staticmethod
    def _extract_document(file_data: bytes, kind: str) -> dict[str, Any]:
        # A separate interpreter makes the wall-clock limit enforceable even
        # inside native decompressors. Send bytes over pipes, never temp files.
        if len(file_data) > 50 * 1024 * 1024:
            return {"success": False, "error": "Document exceeds 50 MB. Split it before uploading."}
        parser = Path(__file__).with_name("document_parser.py")
        command = (
            [sys.executable, "--geist-document-parser", kind]
            if getattr(sys, "frozen", False)
            else [sys.executable, "-I", str(parser), kind]
        )
        try:
            result = subprocess.run(
                command,
                input=file_data, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                check=True, timeout=20,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            parsed = json.loads(result.stdout)
            if not isinstance(parsed, dict) or not isinstance(parsed.get("success"), bool):
                raise ValueError("Invalid document parser response")
            return parsed
        except subprocess.TimeoutExpired:
            return {"success": False, "error": "Processing timed out. Try a smaller file."}
        except (OSError, subprocess.SubprocessError, ValueError):
            return {"success": False, "error": "Document parser failed. Retry processing."}

    @staticmethod
    def _extract_from_csv(file_data: bytes) -> dict[str, Any]:
        """Extract text from CSV files"""
        try:
            # Detect encoding
            detected = chardet.detect(file_data)
            encoding = detected.get('encoding') or 'utf-8'

            text_data = file_data.decode(encoding)
            csv_reader = csv.reader(io.StringIO(text_data))

            rows = []
            for row in csv_reader:
                row_text = ' | '.join(row)
                rows.append(row_text)

            text = '\n'.join(rows)
            return {'success': True, 'text': text}

        except Exception as e:
            return {'success': False, 'error': f'CSV text extraction failed: {str(e)}'}

    @staticmethod
    def _extract_from_json(file_data: bytes) -> dict[str, Any]:
        """Extract text from JSON files"""
        try:
            # Detect encoding
            detected = chardet.detect(file_data)
            encoding = detected.get('encoding') or 'utf-8'

            text_data = file_data.decode(encoding)
            json_data = json.loads(text_data)

            # Convert JSON to readable text format
            text = json.dumps(json_data, indent=2, ensure_ascii=False)
            return {'success': True, 'text': text}

        except Exception as e:
            return {'success': False, 'error': f'JSON text extraction failed: {str(e)}'}

    @staticmethod
    def _extract_from_xml(file_data: bytes) -> dict[str, Any]:
        """Extract text from XML files"""
        try:
            # Detect encoding
            detected = chardet.detect(file_data)
            encoding = detected.get('encoding') or 'utf-8'

            text_data = file_data.decode(encoding)

            # Parse XML and extract text content
            root = ET.fromstring(text_data)
            text_content = []

            def extract_text_recursive(element):
                if element.text and element.text.strip():
                    text_content.append(element.text.strip())
                for child in element:
                    extract_text_recursive(child)
                if element.tail and element.tail.strip():
                    text_content.append(element.tail.strip())

            extract_text_recursive(root)

            # Also include formatted XML for structure
            formatted_xml = ET.tostring(root, encoding='unicode')
            text = f"Extracted Text:\n{' '.join(text_content)}\n\nXML Structure:\n{formatted_xml}"

            return {'success': True, 'text': text}

        except Exception as e:
            return {'success': False, 'error': f'XML text extraction failed: {str(e)}'}

    @staticmethod
    def clean_extracted_text(text: str) -> str:
        """Clean and normalize extracted text"""
        if not text:
            return ""

        # Keep PDF page breaks, including leading/trailing image-only pages.
        text = "\f".join(re.sub(r"\s+", " ", page).strip() for page in text.split("\f"))

        # Limit text length to prevent database issues (e.g., 50KB)
        max_length = 50000
        if len(text) > max_length:
            text = text[:max_length] + "\n\n[Text truncated due to length]"

        return text
