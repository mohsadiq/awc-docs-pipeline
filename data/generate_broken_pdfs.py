"""Generate the deliberately broken sample PDFs into data/pdfs/.

Run: uv run --group data python data/generate_broken_pdfs.py
"""

from pathlib import Path

from PIL import Image, ImageDraw
from reportlab.lib.pagesizes import letter
from reportlab.lib.units import inch
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen.canvas import Canvas

OUT = Path(__file__).parent / "pdfs"

BODY = [
    "Check the tire pressure before every ride.",
    "Clean and lubricate the chain every 200 miles.",
    "Have the brakes inspected at a service center once a year.",
]


def new_canvas(filename: str, title: str, **kwargs) -> Canvas:
    # invariant=1 drops timestamps, so rerunning the script doesn't change file hashes.
    canvas = Canvas(str(OUT / filename), pagesize=letter, invariant=1, **kwargs)
    canvas.setTitle(title)
    return canvas


def text_page(canvas: Canvas, title: str, doc_id: str | None) -> None:
    canvas.setFont("Helvetica-Bold", 16)
    canvas.drawString(inch, 10 * inch, title)
    canvas.setFont("Helvetica", 11)
    for i, line in enumerate(BODY):
        canvas.drawString(inch, (9.5 - 0.3 * i) * inch, line)
    if doc_id:
        canvas.setFont("Helvetica", 8)
        canvas.drawString(
            0.75 * inch,
            0.5 * inch,
            f"Adventure Works Cycles - {doc_id} - Synthetic document for testing",
        )
    canvas.save()


def corrupt() -> None:
    # A PDF header with no objects after it: MuPDF can repair a merely truncated file.
    (OUT / "broken-corrupt.pdf").write_bytes(b"%PDF-1.4\n" + b"not a real pdf body\n" * 20)


def encrypted() -> None:
    title = "Encrypted Service Bulletin"
    canvas = new_canvas("broken-encrypted.pdf", title, encrypt="sample-only")
    text_page(canvas, title, "SVC-9001")


def no_text() -> None:
    # Text drawn into an image, like a scan that was never run through OCR.
    scan = Image.new("L", (850, 1100), 245)
    draw = ImageDraw.Draw(scan)
    for i, line in enumerate(["Scanned Service Bulletin", *BODY]):
        draw.text((100, 100 + 40 * i), line, fill=30)

    canvas = new_canvas("broken-no-text.pdf", "Scanned Service Bulletin")
    canvas.drawImage(ImageReader(scan), 0, 0, *letter)
    canvas.save()


def missing_doc_id() -> None:
    title = "Service Bulletin Without an ID"
    text_page(new_canvas("broken-missing-doc-id.pdf", title), title, None)


def duplicate_doc_id() -> None:
    # MAN-001 belongs to bike-owners-manual.pdf, which sorts before this file.
    title = "Copied Owner's Manual"
    text_page(new_canvas("broken-duplicate-doc-id.pdf", title), title, "MAN-001")


if __name__ == "__main__":
    corrupt()
    encrypted()
    no_text()
    missing_doc_id()
    duplicate_doc_id()
