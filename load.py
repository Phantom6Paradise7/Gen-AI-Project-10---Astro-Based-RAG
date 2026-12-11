import io
import pymupdf
import pytesseract
from PIL import Image


def load_pdf_ocr(pdf_path):
    doc = pymupdf.open(pdf_path)
    pages = []
    for i, page in enumerate(doc, start=1):
        pix = page.get_pixmap(dpi=200)
        img = Image.open(io.BytesIO(pix.tobytes("png")))
        text = pytesseract.image_to_string(img)
        pages.append({
            "page": i,
            "text": text,
            "chars": len(text),
            "method": "pytesseract OCR",
        })
    doc.close()
    return pages
