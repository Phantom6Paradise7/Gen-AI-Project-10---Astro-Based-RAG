import os

os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import argparse
import csv
import datetime
import importlib.metadata
import platform
import time

from load import load_pdf_ocr
from clean import clean_pages
from split import fixed_chunk_pages, semantic_chunk_pages
from embedding import load_embed_model, embed_and_store, EMBED_MODEL_NAME, COLLECTION_NAME
from retrieve import HybridRetriever
from ask import LLM_MODEL, generate_answer, judge_grounded, judge_correct

STUDENT_INFO = "Mansa Bhatt (2502201530048)"
CASE_STUDY = "Case 1 - Asteria Astrology Startup Concept (Hybrid RAG)"
PDF_PATH = "data/Astrology_Startup_Concept_10_Page (1).pdf"
GOLDEN_CSV_PATH = "golden_test_set.csv"
SIMILARITY_THRESHOLD = 0.45
REFUSAL_THRESHOLD = 0.28

DEMO_QUESTIONS = [
    ("Q1", "What are the India astrology-app download statistics for Jan-Nov 2026 according to Sensor Tower?", False),
    ("Q2", "How is Asteria's freemium pricing and monetization model structured?", False),
    ("Q3", "What is the top speed of a Ferrari SF90 Stradale?", True),
]


def load_golden_test_set(csv_path):
    rows = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            keywords = [k.strip() for k in row["keywords"].split("|") if k.strip()]
            is_oos = row["is_oos"].strip().lower() == "true"
            rows.append((row["id"], row["question"], row["reference_answer"], keywords, is_oos))
    return rows


def get_library_versions():
    libs = ["pymupdf", "pillow", "pytesseract", "sentence-transformers", "chromadb", "rank-bm25", "langchain-ollama", "numpy"]
    out = []
    for lib in libs:
        try:
            out.append(f"{lib}=={importlib.metadata.version(lib)}")
        except importlib.metadata.PackageNotFoundError:
            out.append(f"{lib}==unknown")
    return ", ".join(out)


def evaluate_pipeline(pipeline_name, retriever, eval_set, use_hybrid, threshold):
    rows = []
    times = []
    wrongly_refused = 0

    print(f"Pipeline: {pipeline_name}")
    print("ID  | Hit@3 | RR   | Faithfulness | Correctness | Refusal")

    for qid, question, ref_ans, keywords, is_oos in eval_set:
        t0 = time.time()
        chunks = retriever.retrieve_hybrid(question, k=3) if use_hybrid else retriever.retrieve_naive(question, k=3)
        answer, refused, top_score = generate_answer(question, chunks, threshold=threshold)
        elapsed = time.time() - t0
        times.append(elapsed)

        context = "\n\n".join(c["text"] for c in chunks)

        if is_oos:
            hit_str, rr_str = "N/A", "N/A"
            refusal_ok = 1 if refused else 0
            faithfulness = 1 if refused else 0
            correctness = 1 if refused else 0
        else:
            rank = next(
                (i for i, c in enumerate(chunks, 1) if any(kw.lower() in c["text"].lower() for kw in keywords)),
                None,
            )
            hit_val = 1 if rank else 0
            rr_val = round(1.0 / rank, 2) if rank else 0.0
            hit_str, rr_str = str(hit_val), f"{rr_val:.2f}"
            if refused:
                wrongly_refused += 1
                faithfulness, correctness, refusal_ok = 0, 0, 0
            else:
                refusal_ok = 1
                faithfulness = judge_grounded(context, answer)
                correctness = judge_correct(ref_ans, answer)

        print(f"{qid:<3} | {hit_str:<5} | {rr_str:<4} | {faithfulness:<12} | {correctness:<11} | {refusal_ok}")
        rows.append({
            "Pipeline": pipeline_name,
            "ID": qid,
            "Is_OOS": is_oos,
            "Hit@3": hit_str,
            "RR": rr_str,
            "Faithfulness": faithfulness,
            "Answer_Correctness": correctness,
            "Refusal": refusal_ok,
            "Top_Score": top_score,
            "Time_s": round(elapsed, 3),
        })

    in_scope = [r for r in rows if not r["Is_OOS"]]
    oos_rows = [r for r in rows if r["Is_OOS"]]
    summary = {
        "Hit@3": sum(int(r["Hit@3"]) for r in in_scope) / len(in_scope),
        "MRR": sum(float(r["RR"]) for r in in_scope) / len(in_scope),
        "Faithfulness": sum(r["Faithfulness"] for r in rows) / len(rows),
        "Correctness": sum(r["Answer_Correctness"] for r in rows) / len(rows),
        "Refusal_Rate": sum(r["Refusal"] for r in oos_rows) / len(oos_rows),
        "Wrongly_Refused": wrongly_refused,
        "Avg_Time": sum(times) / len(times),
    }
    return rows, summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ask", type=str, default=None, help="Optional extra instructor question for live demo")
    args = parser.parse_args()

    run_start = time.time()

    print("========== STEP 0: RUN INFO ==========")
    print(f"Student / team: {STUDENT_INFO}")
    print(f"Case study    : {CASE_STUDY}")
    print(f"Python version: {platform.python_version()}")
    print(f"Libraries     : {get_library_versions()}")
    print(f"LLM used      : {LLM_MODEL}")
    print(f"Golden set    : {GOLDEN_CSV_PATH}")
    print(f"Run started   : {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

    pages = load_pdf_ocr(PDF_PATH)
    print("===== STEP 1: LOAD & EXTRACT ==========")
    print(f"File: {os.path.basename(PDF_PATH)}")
    print(f"Pages loaded: {len(pages)}")
    print("Page | Characters extracted | Method used")
    for p in pages:
        print(f"{p['page']:<4} | {p['chars']:<20} | {p['method']}")
    print(f"Total characters: {sum(p['chars'] for p in pages)}\n")

    cleaned, clean_stats = clean_pages(pages)
    print("========== STEP 2: CLEAN ==========")
    print(f"Characters before cleaning: {clean_stats['chars_before']}")
    print(f"Characters after cleaning : {clean_stats['chars_after']}")
    print("Method | What was removed or fixed | Count")
    for m_name, m_desc, m_cnt in clean_stats["methods"]:
        print(f"{m_name} | {m_desc} | {m_cnt}")
    print(f"Sample BEFORE (page {clean_stats['sample_page']}, first 300 characters)")
    print(clean_stats["before_sample"])
    print("Sample AFTER (same page, first 300 characters)")
    print(clean_stats["after_sample"] + "\n")

    embed_model = load_embed_model()
    chunks = semantic_chunk_pages(cleaned, embed_model, similarity_threshold=SIMILARITY_THRESHOLD)
    lengths = [len(c["text"]) for c in chunks]
    print("===== STEP 3: CHUNK ==========")
    print("Method: Semantic Chunking (Sentence-Transformer cosine similarity)")
    print(f"Parameters: similarity_threshold={SIMILARITY_THRESHOLD}, min_chars=120, max_chars=700")
    print(f"Number of chunks: {len(chunks)}")
    print(f"Chunk length (characters): min {min(lengths)} | avg {int(sum(lengths)/len(lengths))} | max {max(lengths)}")
    for idx in range(min(2, len(chunks))):
        c = chunks[idx]
        print(f"Sample chunk {idx + 1} ---")
        print(f"id: {c['id']} | metadata: page={c['metadata']['page']}")
        print(c["text"])
    print()

    vectors, embed_time, collection = embed_and_store(chunks, embed_model, collection_name=COLLECTION_NAME)
    print("========== STEP 4: EMBED ==========")
    print(f"Model: sentence-transformers/{EMBED_MODEL_NAME}")
    print(f"Embedding dimension: {vectors.shape[1]}")
    print(f"Vectors created: {len(vectors)}")
    print(f"Time taken: {embed_time:.2f} s\n")

    print("========== STEP 5: VECTOR STORE ==========")
    print("Store: ChromaDB")
    print(f"Collection / index name: {COLLECTION_NAME}")
    print(f"Vectors stored: {collection.count()}")
    print("Distance metric: cosine\n")

    retriever = HybridRetriever(chunks, embed_model, collection)
    demo_q1 = DEMO_QUESTIONS[0][1]
    demo_results = retriever.retrieve_hybrid(demo_q1, k=3)
    print("===== STEP 6: RETRIEVE ==========")
    print(f"Question: {demo_q1}")
    print("Rank | Chunk id | Score  | Dense rank | BM25 rank | RRF score")
    for r in demo_results:
        print(f"{r['rank']:<4} | {r['id']:<8} | {r['score']:<6.4f} | {r['dense_rank']:<10} | {r['bm25_rank']:<9} | {r['rrf_score']:.5f}")
    print()

    print("========== STEP 7: ANSWERS ==========")
    for q_label, q_text, is_oos in DEMO_QUESTIONS:
        top_chunks = retriever.retrieve_hybrid(q_text, k=3)
        ans, refused, top_score = generate_answer(q_text, top_chunks, threshold=REFUSAL_THRESHOLD)
        sources = ", ".join(f"{c['id']} (page {c['page']})" for c in top_chunks)
        if is_oos:
            print(f"{q_label} (out of scope): {q_text}")
            print(f"A{q_label[1:]}: {ans}")
            print(f"Refused: {'YES' if refused else 'NO'} (top score {top_score:.4f}, threshold {REFUSAL_THRESHOLD})\n")
        else:
            print(f"{q_label}: {q_text}")
            print(f"A{q_label[1:]}: {ans}")
            print(f"Sources: {sources}\n")

    if args.ask:
        top_chunks = retriever.retrieve_hybrid(args.ask, k=3)
        ans, refused, top_score = generate_answer(args.ask, top_chunks, threshold=REFUSAL_THRESHOLD)
        sources = ", ".join(f"{c['id']} (page {c['page']})" for c in top_chunks)
        print(f"Q4 (instructor demo): {args.ask}")
        print(f"A4: {ans}")
        print(f"Refused: {'YES' if refused else 'NO'} | Sources: {sources}\n")

    eval_set = load_golden_test_set(GOLDEN_CSV_PATH)
    naive_chunks = fixed_chunk_pages(pages, chunk_size=500, overlap=50)
    _, _, naive_collection = embed_and_store(naive_chunks, embed_model, collection_name="asteria_naive_chunks")
    naive_retriever = HybridRetriever(naive_chunks, embed_model, naive_collection)

    print("========== STEP 8: EVALUATION (K=3) ==========")
    naive_rows, naive_sum = evaluate_pipeline("Naive RAG", naive_retriever, eval_set, use_hybrid=False, threshold=None)
    print()
    req_rows, req_sum = evaluate_pipeline("Required", retriever, eval_set, use_hybrid=True, threshold=REFUSAL_THRESHOLD)

    with open("results.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(naive_rows[0].keys()))
        writer.writeheader()
        writer.writerows(naive_rows + req_rows)

    print("\nSUMMARY")
    print("Pipeline  | Hit Rate @ 3 | MRR  | Answer Correctness | Faithfulness | Refusal Rate")
    print(
        f"Naive RAG | {naive_sum['Hit@3']:.2f}         | {naive_sum['MRR']:.2f} | "
        f"{naive_sum['Correctness']:.2f}               | {naive_sum['Faithfulness']:.2f}         | {naive_sum['Refusal_Rate']:.2f}"
    )
    print(
        f"Required  | {req_sum['Hit@3']:.2f}         | {req_sum['MRR']:.2f} | "
        f"{req_sum['Correctness']:.2f}               | {req_sum['Faithfulness']:.2f}         | {req_sum['Refusal_Rate']:.2f}"
    )
    print(f"Wrongly refused in-scope questions: Naive {naive_sum['Wrongly_Refused']} | Required {req_sum['Wrongly_Refused']}")
    print(f"Average time per question: Naive {naive_sum['Avg_Time']:.2f} s | Required {req_sum['Avg_Time']:.2f} s\n")

    total_time = time.time() - run_start
    print(f"========== RUN COMPLETE: {total_time:.2f} S ==========")


if __name__ == "__main__":
    main()
