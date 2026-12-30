import os
from pathlib import Path

import chromadb
from openai import OpenAI
from pypdf import PdfReader

DATA_DIR = Path("data")
DB_DIR = "chroma_db"
COLLECTION_NAME = "documents"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 100
TOP_K = 3


def load_documents(data_dir: Path = DATA_DIR) -> list[tuple[str, str]]:
    """data/ klasöründeki .txt ve .pdf dosyalarını (ad, metin) olarak okur."""
    docs = []
    for path in sorted(data_dir.glob("*")):
        suffix = path.suffix.lower()
        if suffix == ".txt":
            text = path.read_text(encoding="utf-8")
        elif suffix == ".pdf":
            reader = PdfReader(str(path))
            text = "\n".join(page.extract_text() or "" for page in reader.pages)
        else:
            continue
        docs.append((path.name, text))
    return docs


def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Metni üst üste binen parçalara böler."""
    chunks = []
    start = 0
    while start < len(text):
        chunks.append(text[start:start + size])
        start += size - overlap
    return [c.strip() for c in chunks if c.strip()]


def get_collection():
    client = chromadb.PersistentClient(path=DB_DIR)
    return client.get_or_create_collection(COLLECTION_NAME)


def ingest() -> None:
    """It devides documents and save them to vektor db"""
    docs = load_documents()
    if not docs:
        print("data/ klasöründe .txt veya .pdf bulunamadı.")
        return

    ids, texts, metadatas = [], [], []
    for name, text in docs:
        for i, chunk in enumerate(chunk_text(text)):
            ids.append(f"{name}-{i}")
            texts.append(chunk)
            metadatas.append({"source": name, "chunk": i})

    get_collection().upsert(ids=ids, documents=texts, metadatas=metadatas)
    print(f"{len(docs)} belge, {len(texts)} parça indekslendi.")


def retrieve(question: str, k: int = TOP_K) -> list[tuple[str, dict]]:
    """Soruya anlamca en yakın parçaları getirir."""
    res = get_collection().query(query_texts=[question], n_results=k)
    return list(zip(res["documents"][0], res["metadatas"][0]))


def answer(question: str) -> str:
    """Retrieval + generation: bağlamı bulur ve LLM ile cevap üretir."""
    hits = retrieve(question)
    if not hits:
        return "İlgili bilgi bulunamadı. Önce 'python main.py ingest' komutunu çalıştırın."

    context = "\n\n".join(f"[{m['source']} - parça {m['chunk']}]\n{t}" for t, m in hits)

    # API anahtarı yoksa LLM çağrısı yapmadan bulunan bağlamı gösterir.
    if not os.getenv("OPENAI_API_KEY"):
        return "OPENAI_API_KEY tanımlı değil. Bulunan bağlam:\n\n" + context

    client = OpenAI()
    response = client.chat.completions.create(
        model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        messages=[
            {
                "role": "system",
                "content": (
                    "Sadece verilen bağlama dayanarak Türkçe cevap ver. "
                    "Cevap bağlamda yoksa 'Bu bilgi belgelerde yok' de."
                ),
            },
            {"role": "user", "content": f"Bağlam:\n{context}\n\nSoru: {question}"},
        ],
    )
    return response.choices[0].message.content
