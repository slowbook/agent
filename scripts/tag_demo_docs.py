"""Tag existing Pinecone records as shared demo documents (owner="demo").

Records without an owner are invisible to search, so run this once for
documents you indexed before per-user scoping existed:
    python scripts/tag_demo_docs.py rag_test.pdf NIPS-2017-attention-is-all-you-need-Paper.pdf
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from dotenv import load_dotenv

load_dotenv(ROOT / ".env")
from rag.service import DEMO_OWNER, NAMESPACE, get_rag_service

sources = set(sys.argv[1:])
if not sources:
    sys.exit("Usage: python scripts/tag_demo_docs.py <source file name> [...]")

svc = get_rag_service()
ids = [getattr(v, "id", v) for page in svc.dense.list(namespace=NAMESPACE)
       for v in (page.vectors if hasattr(page, "vectors") else page)]

targets = []
for start in range(0, len(ids), 100):
    res = svc.dense.fetch(ids=ids[start:start + 100], namespace=NAMESPACE)
    targets += [vid for vid, v in res.vectors.items() if v.metadata.get("source") in sources]

for index in filter(None, (svc.dense, svc.sparse)):
    for vid in targets:
        index.update(id=vid, set_metadata={"owner": DEMO_OWNER}, namespace=NAMESPACE)
print(f"Tagged {len(targets)} chunks as '{DEMO_OWNER}' in dense{' and sparse' if svc.sparse else ''} indexes.")
