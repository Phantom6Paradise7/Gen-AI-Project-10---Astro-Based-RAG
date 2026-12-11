import re
from rank_bm25 import BM25Okapi


def tokenize(text):
    return re.findall(r"\w+", text.lower())


class HybridRetriever:
    def __init__(self, chunks, embed_model, collection, rrf_k=60):
        self.chunks = chunks
        self.embed_model = embed_model
        self.collection = collection
        self.rrf_k = rrf_k
        self.bm25 = BM25Okapi([tokenize(c["text"]) for c in chunks])

    def retrieve_naive(self, question, k=3):
        q_emb = self.embed_model.encode([question], normalize_embeddings=True, show_progress_bar=False).tolist()
        res = self.collection.query(query_embeddings=q_emb, n_results=min(k, len(self.chunks)))
        results = []
        for rank, (cid, doc, meta, dist) in enumerate(
            zip(res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]),
            start=1,
        ):
            results.append({
                "rank": rank,
                "id": cid,
                "text": doc,
                "page": meta["page"],
                "score": round(1.0 - dist, 4),
            })
        return results

    def retrieve_hybrid(self, question, k=3):
        n_all = len(self.chunks)
        q_emb = self.embed_model.encode([question], normalize_embeddings=True, show_progress_bar=False).tolist()
        res = self.collection.query(query_embeddings=q_emb, n_results=n_all)

        dense_ranks = {}
        dense_scores = {}
        for rank, (cid, dist) in enumerate(zip(res["ids"][0], res["distances"][0]), start=1):
            dense_ranks[cid] = rank
            dense_scores[cid] = round(1.0 - dist, 4)

        bm25_scores = self.bm25.get_scores(tokenize(question))
        bm25_order = sorted(range(n_all), key=lambda idx: bm25_scores[idx], reverse=True)
        bm25_ranks = {self.chunks[idx]["id"]: rank for rank, idx in enumerate(bm25_order, start=1)}

        fused = []
        for c in self.chunks:
            cid = c["id"]
            d_rank = dense_ranks[cid]
            b_rank = bm25_ranks[cid]
            rrf = (1.0 / (self.rrf_k + d_rank)) + (1.0 / (self.rrf_k + b_rank))
            fused.append({
                "id": cid,
                "text": c["text"],
                "page": c["metadata"]["page"],
                "score": dense_scores[cid],
                "dense_rank": d_rank,
                "bm25_rank": b_rank,
                "rrf_score": round(rrf, 5),
            })

        fused.sort(key=lambda x: x["rrf_score"], reverse=True)
        for rank, item in enumerate(fused[:k], start=1):
            item["rank"] = rank
        return fused[:k]
