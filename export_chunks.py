import json
from src.retriever import load_store
from collections import Counter

store = load_store()

index_to_docstore_id = store.index_to_docstore_id
dump = []

for i in range(store.index.ntotal):
    doc_id = index_to_docstore_id[i]
    doc = store.docstore.search(doc_id)

    dump.append({
        "id": doc_id,
        "text": doc.page_content,
        "meta": doc.metadata
    })

dump.sort(key=lambda c: (str(c["meta"].get("session", "")), c["id"]))

with open("faiss_dump.json", "w", encoding="utf-8") as f:
    json.dump(dump, f, indent=2, ensure_ascii=False)

print(f"Exported {len(dump)} chunks to faiss_dump.json")

counts = Counter(str(c["meta"].get("session", "?")) for c in dump)

for session in sorted(counts):
    print(f"Session {session}: {counts[session]} chunks")