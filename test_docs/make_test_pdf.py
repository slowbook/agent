"""Generate test_docs/rag_test.pdf covering every RAG indexing path."""
from pathlib import Path
import pymupdf

OUT = Path(__file__).with_name("rag_test.pdf")
W, H = 595, 842  # A4 points
doc = pymupdf.open()

def title(page, text):
    page.insert_text((60, 70), text, fontsize=18)

# 1. Plain text -> PyMuPDF only, no Gemini call
p = doc.new_page(width=W, height=H)
title(p, "Northwind Robotics - Employee Handbook 2026")
p.insert_textbox(pymupdf.Rect(60, 100, 535, 700), (
    "Annual performance reviews are held every December. Each employee meets "
    "their manager to review goals set in January.\n\n"
    "Remote work: employees may work remotely up to 3 days per week with "
    "manager approval. The office is closed on the last Friday of each month "
    "for the company-wide 'Builder Day'.\n\n"
    "Leave policy: full-time staff receive 24 days of paid leave per year. "
    "Unused leave of up to 5 days can be carried over to the next year."
), fontsize=11)

# 2. Raster image (bar chart drawn, then flattened to a PNG) -> get_images()
tmp = pymupdf.open(); tp = tmp.new_page(width=400, height=260)
tp.insert_text((20, 25), "Units shipped per quarter (2026)", fontsize=13)
for i, (q, v, c) in enumerate([("Q1", 120, (0.2, 0.4, 0.8)), ("Q2", 180, (0.2, 0.6, 0.3)),
                                ("Q3", 150, (0.9, 0.6, 0.1)), ("Q4", 210, (0.8, 0.2, 0.2))]):
    x = 50 + i * 85
    tp.draw_rect(pymupdf.Rect(x, 230 - v, x + 55, 230), color=c, fill=c)
    tp.insert_text((x + 15, 248), q, fontsize=11)
    tp.insert_text((x + 12, 225 - v), str(v), fontsize=11)
png = tp.get_pixmap(dpi=150).tobytes("png")
p = doc.new_page(width=W, height=H)
title(p, "Section 2: Production")
p.insert_text((60, 110), "Shipments grew strongly in the second half of the year.", fontsize=11)
p.insert_image(pymupdf.Rect(60, 140, 460, 400), stream=png)

# 3. Table -> find_tables()
p = doc.new_page(width=W, height=H)
title(p, "Section 3: Office Locations")
rows = [("City", "Employees", "Opened"), ("Pune", "140", "2019"),
        ("Austin", "85", "2021"), ("Berlin", "60", "2023"), ("Osaka", "35", "2025")]
x0, y0, cw, rh = 60, 110, 150, 28
for r, row in enumerate(rows):
    for c, cell in enumerate(row):
        rect = pymupdf.Rect(x0 + c * cw, y0 + r * rh, x0 + (c + 1) * cw, y0 + (r + 1) * rh)
        p.draw_rect(rect, color=(0, 0, 0), width=0.8)
        p.insert_text((rect.x0 + 8, rect.y0 + 19), cell, fontsize=11)

# 4. Vector line chart (many drawing paths, no raster image) -> get_drawings()
p = doc.new_page(width=W, height=H)
title(p, "Section 4: Customer Satisfaction")
p.draw_line((80, 400), (500, 400)); p.draw_line((80, 400), (80, 150))
scores = [72, 75, 74, 79, 83, 81, 86, 88, 87, 90, 91, 93]
pts = [(80 + i * 37, 400 - (s - 60) * 7) for i, s in enumerate(scores)]
for a, b in zip(pts, pts[1:]):
    p.draw_line(a, b, color=(0.1, 0.3, 0.8), width=2)
for i, (x, y) in enumerate(pts):
    p.draw_circle((x, y), 3, color=(0.1, 0.3, 0.8), fill=(0.1, 0.3, 0.8))
    p.draw_line((x, 400), (x, 404))
    p.insert_text((x - 8, 418), ["J","F","M","A","M","J","J","A","S","O","N","D"][i], fontsize=9)
p.insert_text((200, 140), "Monthly CSAT score (%) - Dec peak: 93", fontsize=11)

# 5. Scanned page: text rendered to an image, no text layer -> Gemini OCR
tmp2 = pymupdf.open(); sp = tmp2.new_page(width=W, height=H)
sp.insert_textbox(pymupdf.Rect(60, 80, 535, 500), (
    "Section 5: Security Policy (scanned)\n\n"
    "All laptops must use full-disk encryption. Passwords must be at least "
    "14 characters and rotated every 180 days. Report lost devices to "
    "security@northwind.example within 2 hours."
), fontsize=13)
p = doc.new_page(width=W, height=H)
p.insert_image(p.rect, stream=sp.get_pixmap(dpi=120).tobytes("png"))

doc.save(OUT)
print(f"Wrote {OUT}")
