"""Copy figures cropped on this machine (extracted_images/) into Postgres.

Run once after switching to Postgres figure storage, so a deployed server can
show figures for documents that were indexed locally:
    python scripts/backfill_figures.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv

load_dotenv(ROOT / ".env")

from rag import figure_store

if not figure_store.enabled():
    sys.exit("POSTGRES_DB_URI is not set.")

records = []
for manifest in (ROOT / "extracted_images").glob("*/manifest.json"):
    for fig in json.loads(manifest.read_text(encoding="utf-8")):
        png = manifest.parent / f"{fig['image_id']}.png"
        if png.is_file():
            records.append({
                **{k: fig.get(k) for k in ("image_id", "source", "page", "kind", "summary", "ocr_text")},
                "png": png.read_bytes(),
            })
            print(f"  {fig['image_id']}  {fig.get('kind')}  page {fig.get('page')}  {fig.get('source')}")

print(f"Saved {figure_store.save(records)} of {len(records)} figures to Postgres.")
