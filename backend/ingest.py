import os
import json
from dotenv import load_dotenv
from pinecone import Pinecone
from langchain_huggingface import HuggingFaceEmbeddings

from rag_utils import CONSTITUTION_PATH, format_constitution_doc

load_dotenv()
PINECONE_KEY = os.getenv("PINECONE_API_KEY")

# 1. Setup Pinecone
pc = Pinecone(api_key=PINECONE_KEY)
index = pc.Index("samvidhan-index")

# 2. Setup Local Embeddings (768 dimensions matching all-mpnet-base-v2)
print("📥 Loading Local Embedding Model (This happens once)...")
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-mpnet-base-v2")

# 3. Load Data (case-safe Data/ path)
with open(CONSTITUTION_PATH, "r", encoding="utf-8") as f:
    data = json.load(f)

# Start at 0 so the Preamble is also indexed
START_INDEX = 0
print(f"🚀 Starting Local Upload from index {START_INDEX} ({len(data)} total entries)...")

vectors = []
for i, item in enumerate(data):
    if i < START_INDEX:
        continue

    doc_id, text = format_constitution_doc(item)
    if not text.strip():
        continue

    try:
        vector = embeddings.embed_query(text)
        vectors.append({
            "id": doc_id,
            "values": vector,
            "metadata": {"text": text},
        })
        print(f"   Generated: {doc_id}")

        if len(vectors) >= 20:
            index.upsert(vectors=vectors)
            vectors = []
            print("   💾 Saved batch.")

    except Exception as e:
        print(f"   ❌ Error on {doc_id}: {e}")

if vectors:
    index.upsert(vectors=vectors)
    print("\n✅ Upload Complete! No API limits used.")
