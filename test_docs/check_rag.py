"""Index test_docs/rag_test.pdf and run one question per indexing path."""
import logging
import sys
from pathlib import Path

import time

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rag.service import get_rag_service, resolve_image

logging.basicConfig(level=logging.INFO, format="%(message)s")
for noisy in ("httpx", "pinecone", "google_genai"):
    logging.getLogger(noisy).setLevel(logging.WARNING)

QUESTIONS = {
    "text page (PyMuPDF)": "How many days of paid leave do employees get?",
    "raster image (Gemini)": "How many units were shipped in Q4?",
    "table (Gemini)": "How many employees work in the Berlin office?",
    "vector chart (Gemini)": "What was the customer satisfaction score in December?",
    "scanned page (Gemini OCR)": "How long must passwords be?",
}

svc = get_rag_service()
start = time.time()
print(svc.index_file(str(Path(__file__).with_name("rag_test.pdf"))))
print(f"Indexing took {time.time() - start:.1f}s")
time.sleep(10)  # Pinecone is eventually consistent; give new records a moment

for label, question in QUESTIONS.items():
    print(f"\n=== {label}: {question}")
    context = svc.retrieve(question)
    print(context.split("\n\n---\n\n")[0][:400])  # top-ranked chunk
    for marker in set(__import__("re").findall(r"\[\[image:([^\]]+)\]\]", context)):
        rec = resolve_image(marker)
        print(f"  figure {marker}: {'OK ' + rec['path'] if rec else 'MISSING'}")
