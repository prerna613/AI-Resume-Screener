"""
resume_parser.py
----------------
Extracts plain text from PDF and DOCX resume files.

Supported formats:
    - PDF  (.pdf)  — via PyPDF2
    - Word (.docx) — via python-docx

Usage:
    from resume_parser import extract_text

    text = extract_text("path/to/resume.pdf")
    print(text)
"""

import os
from pathlib import Path


def _extract_from_pdf(file_path: str) -> str:
    """Extract text from a PDF file using PyPDF2."""
    try:
        import PyPDF2
    except ImportError as e:
        raise ImportError(
            "PyPDF2 is required for PDF parsing. "
            "Install it with: pip install PyPDF2"
        ) from e

    text_parts = []

    with open(file_path, "rb") as f:
        reader = PyPDF2.PdfReader(f)

        if reader.is_encrypted:
            raise ValueError(
                f"PDF '{file_path}' is encrypted and cannot be read without a password."
            )

        for page_num, page in enumerate(reader.pages, start=1):
            try:
                page_text = page.extract_text()
                if page_text:
                    text_parts.append(page_text)
            except Exception as e:
                # Skip unreadable pages but warn the caller
                print(f"Warning: Could not extract text from page {page_num}: {e}")

    return "\n".join(text_parts)


def _extract_from_docx(file_path: str) -> str:
    """Extract text from a DOCX file using python-docx."""
    try:
        import docx
    except ImportError as e:
        raise ImportError(
            "python-docx is required for DOCX parsing. "
            "Install it with: pip install python-docx"
        ) from e

    document = docx.Document(file_path)
    text_parts = []

    # Body paragraphs
    for paragraph in document.paragraphs:
        if paragraph.text.strip():
            text_parts.append(paragraph.text)

    # Tables (each cell on its own line, rows separated by newline)
    for table in document.tables:
        for row in table.rows:
            row_cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if row_cells:
                text_parts.append("  |  ".join(row_cells))

    return "\n".join(text_parts)


def extract_text(file_path: str) -> str:
    """
    Extract plain text from a resume file.

    Supports PDF (.pdf) and Word (.docx) formats.

    Parameters
    ----------
    file_path : str
        Absolute or relative path to the resume file.

    Returns
    -------
    str
        The full text content of the resume, with pages / sections
        separated by newlines.

    Raises
    ------
    FileNotFoundError
        If the file does not exist at the given path.
    ValueError
        If the file extension is not supported, or the PDF is encrypted.
    ImportError
        If the required parsing library is not installed.
    """
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"File not found: '{file_path}'")

    if not path.is_file():
        raise ValueError(f"Path is not a file: '{file_path}'")

    extension = path.suffix.lower()

    if extension == ".pdf":
        return _extract_from_pdf(str(path))
    elif extension == ".docx":
        return _extract_from_docx(str(path))
    else:
        raise ValueError(
            f"Unsupported file type '{extension}'. "
            "Supported formats: .pdf, .docx"
        )


# ---------------------------------------------------------------------------
# Quick smoke-test — run this file directly: python resume_parser.py <path>
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import sys

    if len(sys.argv) != 2:
        print("Usage: python resume_parser.py <path/to/resume.pdf|.docx>")
        sys.exit(1)

    target = sys.argv[1]
    try:
        extracted = extract_text(target)
        print(f"--- Extracted text from '{target}' ---\n")
        print(extracted)
    except (FileNotFoundError, ValueError, ImportError) as err:
        print(f"Error: {err}")
        sys.exit(1)