"""Part 2 — Flat RAG: tìm top-k chunk một lần, ghép ngữ cảnh rồi tạo câu trả lời.
generate và ANSWER_SYSTEM được dùng chung cho các hệ thống có retrieval.
closed_book là mốc so sánh không cung cấp tài liệu và có prompt riêng.
Chạy: python -m kb.flat_rag "How do I check WebGL support?"
"""
from __future__ import annotations

import sys

from . import llm
from .retriever import get_retriever

ANSWER_SYSTEM = """You answer questions about the Graph Nexus JavaScript SDK using ONLY the provided context.
Rules:
- Use only facts stated in the context. Do not use outside knowledge.
- Cite the source page slug in square brackets after each fact, e.g. [graph-nexus-integrations-webgl].
- If the context does not contain the answer, reply exactly: "The documentation does not cover this." and stop.
- If two sources contradict each other, say so explicitly and cite both sides instead of choosing one.
- Be concise: at most 6 sentences or a short list."""


def format_chunks(chunks: list[dict]) -> str:
    """Ghép danh sách chunk thành chuỗi ngữ cảnh, cách nhau bằng một dòng trống.
    Mỗi đoạn có tiền tố [slug] để model biết nguồn và trích dẫn được.
    """
    return "\n\n".join(f"[{c['slug']}] {c['text']}" for c in chunks)


def generate(question: str, context: str, max_tokens: int = 500) -> str:
    """Tạo câu trả lời từ question và context bằng model strong.
    Dùng chung ANSWER_SYSTEM cho các hệ thống có retrieval để so sánh nhất quán.
    max_tokens giới hạn đầu ra; trả về chuỗi đã bỏ khoảng trắng hai đầu. Có thể gọi API.
    """
    prompt = f"Context:\n{context}\n\nQuestion: {question}\n\nAnswer:"
    return llm.chat(prompt, system=ANSWER_SYSTEM, tier="strong", max_tokens=max_tokens).strip()


def closed_book(question: str) -> dict:
    """Cho model strong trả lời khi không cung cấp tài liệu (mốc so sánh closed_book).
    SDK trong lab là hư cấu nên câu trả lời có thể bịa thông tin.
    Trả về answer, pages rỗng và context_tokens=0.
    """
    text = llm.chat(f"Question about the Graph Nexus JavaScript SDK: {question}\nAnswer concisely.",
                    system="You are a helpful JavaScript expert.", tier="strong", max_tokens=500)
    return {"answer": text.strip(), "pages": [], "context_tokens": 0}


def answer(question: str, k: int = 6, strategy: str = "heading") -> dict:
    """Flat RAG: tìm k chunk bằng strategy, ghép ngữ cảnh rồi gọi generate đúng một lần.
    Trả về answer, danh sách slug không trùng theo thứ tự xuất hiện và số token ngữ cảnh ước lượng.
    """
    chunks = get_retriever(strategy).search(question, k)
    context = format_chunks(chunks)
    return {"answer": generate(question, context), "pages": list(dict.fromkeys(c["slug"] for c in chunks)),
            "context_tokens": llm.approx_tokens(context)}


if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) or "Does PDF export in Nexus require any third-party library?"
    out = answer(q)
    print(out["answer"], "\n\npages:", ", ".join(out["pages"]))
