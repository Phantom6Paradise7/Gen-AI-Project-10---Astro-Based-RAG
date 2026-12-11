import re
import numpy as np


def fixed_chunk_pages(pages, chunk_size=500, overlap=50):
    chunks = []
    chunk_idx = 1
    step = max(1, chunk_size - overlap)
    for page_obj in pages:
        text = page_obj["text"].strip()
        if not text:
            continue
        for start in range(0, len(text), step):
            piece = text[start:start + chunk_size].strip()
            if piece:
                chunks.append({
                    "id": f"N{chunk_idx:03d}",
                    "text": piece,
                    "metadata": {"page": page_obj["page"]},
                })
                chunk_idx += 1
            if start + chunk_size >= len(text):
                break
    return chunks


def semantic_chunk_pages(cleaned_pages, embed_model, similarity_threshold=0.45, max_chars=700, min_chars=120):
    chunks = []
    chunk_idx = 1

    for page_obj in cleaned_pages:
        page_num = page_obj["page"]
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", page_obj["text"]) if s.strip()]
        if not sentences:
            continue

        sent_embs = embed_model.encode(sentences, normalize_embeddings=True, show_progress_bar=False)
        page_chunks = []
        current = [sentences[0]]

        for i in range(1, len(sentences)):
            sim = float(np.dot(sent_embs[i - 1], sent_embs[i]))
            current_text = " ".join(current)
            if (sim < similarity_threshold and len(current_text) >= min_chars) or (
                len(current_text) + len(sentences[i]) > max_chars
            ):
                page_chunks.append(current_text)
                current = [sentences[i]]
            else:
                current.append(sentences[i])

        if current:
            tail = " ".join(current)
            if page_chunks and len(tail) < min_chars:
                page_chunks[-1] = page_chunks[-1] + " " + tail
            else:
                page_chunks.append(tail)

        for text in page_chunks:
            chunks.append({
                "id": f"C{chunk_idx:03d}",
                "text": text,
                "metadata": {"page": page_num},
            })
            chunk_idx += 1

    return chunks
