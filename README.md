# Asteria Hybrid RAG Pipeline

Modular OCR-based Hybrid RAG pipeline built on the 10-page Asteria Astrology Startup Concept PDF.

## Pipeline Overview
- Load & Extract: pytesseract OCR via PyMuPDF with page numbers (load.py)
- Clean: Whitespace, Header & Footer, Page Number, Duplicate Text, and Text Normalization (clean.py)
- Chunk: Semantic chunking using Sentence-Transformer cosine similarity (split.py)
- Embed & Store: sentence-transformers/all-MiniLM-L6-v2 + ChromaDB cosine index (embedding.py)
- Retrieve: Hybrid search combining Dense + BM25 via Reciprocal Rank Fusion, K=3 (retrieve.py)
- Generate & Evaluate: Ollama qwen2.5:1.5b with out-of-scope refusal threshold (0.28) evaluated against golden_test_set.csv (ask.py, main.py)

## Evaluation Summary (K=3)
- Naive RAG: Hit Rate @ 3 = 0.75 | MRR = 0.75 | Answer Correctness = 0.60 | Faithfulness = 0.80 | Refusal Rate = 0.00
- Required : Hit Rate @ 3 = 0.92 | MRR = 0.71 | Answer Correctness = 0.73 | Faithfulness = 1.00 | Refusal Rate = 1.00 (Wrongly refused: 0)

## Run
- Full run: python3 -u main.py | tee terminal_output.txt
- Live demo with instructor question: python3 -u main.py --ask "Your question here"

## Terminal Outputs Screenshots link
- https://docs.google.com/document/d/1klaYkBweg9F0vUH7B8ZBj4IPcQcZ4yTilfvrwbTA8WM/edit?usp=sharing
