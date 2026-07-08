"""
build_db.py — Δημιουργία / Ανανέωση της βάσης γνώσης

Χρήση:
  python build_db.py

Για να προσθέσεις νέο έγγραφο:
  1. Βάλε το PDF στο φάκελο ds_docs/
  2. Αν είναι πρόγραμμα διδασκαλίας, βεβαιώσου ότι το όνομά του περιέχει τη λέξη "προγραμμα"
  3. Τρέξε: python build_db.py

Τύποι εγγράφων (αυτόματη ανίχνευση από το όνομα αρχείου):
  - "προγραμμα" στο όνομα → curriculum  (πρόγραμμα διδασκαλίας)
  - οτιδήποτε άλλο       → document    (γενικό έγγραφο)

Δεδομένα κατευθύνσεων → directions.json (εξαιρούνται τα slides που εξάγουν κακό κείμενο)
"""

import os
import json
from dotenv import load_dotenv
load_dotenv('.env')

from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams

QDRANT_PATH     = './qdrant_db'
DS_DOCS_DIR     = './ds_docs'
COLLECTION_NAME = 'ds_unipi'
EMBEDDING_MODEL = 'bge-m3'
DIRECTIONS_FILE = './directions.json'


def read_pdf(path: str) -> str:
    reader = PdfReader(path)
    pages = [page.extract_text() or '' for page in reader.pages]
    return '\n\n'.join(p.strip() for p in pages if p.strip())


def detect_type(filename: str) -> str:
    name = filename.lower()
    if 'προγραμμα' in name or 'programma' in name or 'timetable' in name:
        return 'curriculum'
    return 'document'


def main():
    print(f"=== Χτίσιμο Βάσης Γνώσης ({COLLECTION_NAME}) ===\n")

    client = QdrantClient(path=QDRANT_PATH)
    client.recreate_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=1024, distance=Distance.COSINE),
    )
    client.close()
    print("✓ Βάση μηδενίστηκε.")

    all_docs  = []
    dir_docs  = []

    print(f"\n[1/3] Ανάγνωση PDF από {DS_DOCS_DIR}/")
    for fname in sorted(os.listdir(DS_DOCS_DIR)):
        if not fname.endswith('.pdf'):
            continue
        text = read_pdf(os.path.join(DS_DOCS_DIR, fname))
        if not text:
            print(f"  EMPTY  {fname}")
            continue
        doc_type = detect_type(fname)
        all_docs.append(Document(
            page_content=text,
            metadata={'title': fname, 'type': doc_type, 'source': f'ds_docs/{fname}'}
        ))
        print(f"  [{doc_type}]  {fname}")

    print(f"\n[2/3] Ανάγνωση κατευθύνσεων από {DIRECTIONS_FILE}")
    if os.path.exists(DIRECTIONS_FILE):
        with open(DIRECTIONS_FILE, encoding='utf-8') as f:
            for d in json.load(f):
                dir_docs.append(Document(
                    page_content=d['content'],
                    metadata={
                        'title':     d['title'],
                        'type':      'direction_info',
                        'direction': d['direction'],
                        'source':    f"directions.json#{d['direction']}",
                    }
                ))
                print(f"  [direction_info]  {d['title']}")
    else:
        print(f" Δεν βρέθηκε {DIRECTIONS_FILE}")

    print(f"\n[3/3] Δημιουργία embeddings και αποθήκευση στο Qdrant...")

    splitter_doc = RecursiveCharacterTextSplitter(chunk_size=800,  chunk_overlap=150)
    splitter_dir = RecursiveCharacterTextSplitter(chunk_size=2000, chunk_overlap=0)

    chunks = splitter_doc.split_documents(all_docs) + splitter_dir.split_documents(dir_docs)
    print(f"  > Σύνολο chunks: {len(chunks)}")

    QdrantVectorStore.from_documents(
        documents=chunks,
        embedding=OllamaEmbeddings(model=EMBEDDING_MODEL),
        collection_name=COLLECTION_NAME,
        path=QDRANT_PATH,
    )

    print("\n Έτοιμο!")


if __name__ == "__main__":
    main()
