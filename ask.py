from langchain_ollama import ChatOllama

LLM_MODEL = "qwen2.5:1.5b"
REFUSAL_MSG = (
    "I cannot answer this question because it is outside the scope of the Asteria Astrology Startup Concept document."
)
llm = ChatOllama(model=LLM_MODEL, temperature=0)


def generate_answer(question, retrieved_chunks, threshold=None):
    top_score = max((c["score"] for c in retrieved_chunks), default=0.0)
    if threshold is not None and top_score < threshold:
        return REFUSAL_MSG, True, top_score

    context = "\n\n".join(f"[{c['id']} | Page {c['page']}] {c['text']}" for c in retrieved_chunks)
    prompt = (
        "Answer the user's question using ONLY the provided context from the Asteria Astrology Startup Concept.\n"
        "Be accurate and concise (2-4 sentences). If the context does not answer the question, state clearly that it is out of scope.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {question}\n"
        "Answer:"
    )
    reply = llm.invoke(prompt).content.strip()
    refused = "out of scope" in reply.lower() or "cannot answer" in reply.lower()
    return reply, refused, top_score


def judge_grounded(context, answer):
    prompt = (
        f"Context:\n{context}\n\nAnswer:\n{answer}\n\n"
        "Is the answer supported by the context without inventing facts? Reply ONLY YES or NO."
    )
    return 1 if llm.invoke(prompt).content.strip().lower().startswith("yes") else 0


def judge_correct(reference, answer):
    prompt = (
        f"Reference:\n{reference}\n\nAnswer:\n{answer}\n\n"
        "Does the answer accurately convey the main facts of the reference? Reply ONLY YES or NO."
    )
    return 1 if llm.invoke(prompt).content.strip().lower().startswith("yes") else 0
