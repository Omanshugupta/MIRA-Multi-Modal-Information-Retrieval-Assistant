from sentence_transformers import SentenceTransformer

def generate_embeddings(chunks, model_name="all-MiniLM-L6-v2"):
    """
    Generates embeddings for text chunks using a local SentenceTransformer model.
    This avoids Gemini quotas and API limits.
    """

    if not chunks:
        print("[embedding] No chunks to embed.")
        return []

    print(f"[embedding] Loading local embedding model: {model_name}...")
    model = SentenceTransformer(model_name)

    print(f"[embedding] Generating embeddings for {len(chunks)} chunks...")

    embeddings = model.encode(chunks, show_progress_bar=True)

    print(f"[embedding] Successfully generated {len(embeddings)} vectors.")
    return embeddings.tolist()
