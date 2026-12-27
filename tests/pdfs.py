"""Makes small PDFs, so the tests need no downloads."""
from pathlib import Path

from fpdf import FPDF
from fpdf.enums import EncryptionMethod


def make_pdf(path: Path, pages: list[str], password: str | None = None, owner_password: str | None = None) -> Path:
    """One PDF page for each text. An empty text gives a page with nothing to read, like a scan.

    password is needed to open the file; owner_password only restricts editing or copying.
    """
    pdf = FPDF()
    pdf.set_font("Helvetica", size=11)
    for text in pages:
        pdf.add_page()
        if text:
            pdf.multi_cell(0, 6, text)
    if password or owner_password:
        pdf.set_encryption(owner_password=owner_password or f"{password}-owner", user_password=password,
                           encryption_method=EncryptionMethod.AES_128)
    pdf.output(str(path))
    return path
