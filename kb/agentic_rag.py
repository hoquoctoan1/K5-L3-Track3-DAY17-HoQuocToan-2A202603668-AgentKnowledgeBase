"""Part 3 — Agent tự quyết định có cần tìm thêm bằng chứng trước khi trả lời.
Evidence là nội dung đã thu thập; judge dùng model fast kiểm tra đủ mọi ý chưa.
Các công cụ: search tìm đoạn, open_page đọc trang, follow_links liệt kê trang liên quan.
Luồng dự kiến: tìm ban đầu -> đánh giá -> gọi công cụ -> lặp hoặc trả lời.
judge điều khiển việc tìm kiếm; answer quản lý vòng lặp và tạo câu trả lời cuối."""
from __future__ import annotations

import json
import sys
from functools import lru_cache

from . import llm
from .crawl import load_pages
from .flat_rag import format_chunks, generate
from .retriever import get_retriever

MAX_EVIDENCE_CHARS = 14000      # Giới hạn ngữ cảnh cho cả model điều phối và model trả lời
PAGE_CHARS = 5000               # Cắt nội dung trang dài khi dùng open_page

JUDGE_SYSTEM = """You control retrieval for a question-answering agent over the Graph Nexus SDK docs.
Look at the question and the evidence collected so far. Evidence is SUFFICIENT only if a careful reader
could answer EVERY part of the question from it alone, without guessing.

Reply with one JSON object and nothing else:
{"sufficient": true|false,
 "missing": "<which part of the question is not yet supported; empty if sufficient>",
 "action": "answer" | "search" | "open_page" | "follow_links",
 "arg": "<search query, or a page slug from the evidence>"}

Actions:
- search: keyword search with a NEW query (name the API symbol or feature for the missing part).
- open_page: read the full page when a snippet is cut off or a section is clearly relevant.
- follow_links: list the pages a given page links to, when the answer is probably one hop away.
- answer: only when sufficient.
Tips: multi-part questions usually need one search per part. For "does X need / support Y" questions,
look for a second page that confirms or contradicts the first. Never repeat a previous action."""


@lru_cache(maxsize=1)
def _pages() -> dict[str, dict]:
    """Đọc corpus thành dict ánh xạ slug sang dữ liệu trang.
    lru_cache giữ kết quả trong bộ nhớ để các công cụ không phải đọc lại file."""
    return {p["slug"]: p for p in load_pages()}


# --- Công cụ lấy bằng chứng
def tool_search(query: str, k: int = 4) -> list[dict]:
    """Tìm k đoạn liên quan đến query bằng Retriever.
    Chỉ trả về id, slug và text để đưa vào kho bằng chứng (evidence) của agent."""
    return [{"id": c["id"], "slug": c["slug"], "text": c["text"]} for c in get_retriever().search(query, k)]


def tool_open_page(slug: str) -> list[dict]:
    """Đọc nội dung một trang theo slug; bỏ khoảng trắng và dấu [] bao quanh slug.
    Trả về danh sách một bằng chứng với id slug#page, nội dung bị cắt ở PAGE_CHARS.
    Nếu không tìm thấy trang thì trả về danh sách rỗng."""
    page = _pages().get(slug.strip().strip("[]"))
    if not page:
        return []
    return [{"id": f"{page['slug']}#page", "slug": page["slug"],
             "text": f"{page['title']} (full page)\n\n{page['markdown'][:PAGE_CHARS]}"}]


def tool_follow_links(slug: str) -> list[dict]:
    """Liệt kê các trang được liên kết từ trang có slug đã cho, kèm trang next nếu có.
    Chỉ giữ đích tồn tại trong corpus. Kết quả là một bằng chứng dạng danh sách tên trang,
    chưa phải nội dung các trang đích; slug không tồn tại thì trả về danh sách rỗng."""
    page = _pages().get(slug.strip().strip("[]"))
    if not page:
        return []
    lines = [f"- {s}: {_pages()[s]['title']}" for s in page["links"] if s in _pages()]
    if page.get("next") in _pages():
        lines.append(f"- {page['next']}: {_pages()[page['next']]['title']} (next page)")
    return [{"id": f"{page['slug']}#links", "slug": page["slug"],
             "text": f"Pages linked from {page['slug']}:\n" + "\n".join(lines)}]


TOOLS = {"search": tool_search, "open_page": tool_open_page, "follow_links": tool_follow_links}


def _context(evidence: dict[str, dict]) -> str:
    """Ghép các bằng chứng thành văn bản có nguồn [slug].
    Nếu quá MAX_EVIDENCE_CHARS, giữ phần cuối của văn bản; bằng chứng cũ ở đầu có thể bị cắt."""
    text = format_chunks(list(evidence.values()))
    return text[-MAX_EVIDENCE_CHARS:] if len(text) > MAX_EVIDENCE_CHARS else text


# --- Vòng lặp điều phối agent
def judge(question: str, evidence: dict[str, dict], history: list[dict]) -> dict:
    """Dùng model fast đánh giá bằng chứng đã đủ trả lời mọi ý chưa.
    Đầu vào: question, evidence (dict theo id), history (các hành động đã làm).
    Luôn trả về dict có sufficient (bool), missing (str), action (str), arg (str).
    Các hành động hợp lệ: search, open_page, follow_links, answer.
    Cần xử lý JSON lỗi và có kết quả dự phòng an toàn; xem HINTS.md Part 3."""
    prompt = (
        f"Question: {question}\n\nEvidence:\n{_context(evidence)}\n\n"
        f"Known page slugs: {json.dumps(list(dict.fromkeys(it['slug'] for it in evidence.values())))}\n"
        f"Previous actions: {json.dumps(history, ensure_ascii=False)}\n"
        "Do not repeat a previous action. Return the JSON verdict."
    )
    raw = llm.chat(prompt, system=JUDGE_SYSTEM, tier="fast", max_tokens=300)
    verdict = llm.parse_json(raw, default={})
    if not isinstance(verdict, dict):
        verdict = {}

    # Không xem chuỗi "false" là True như bool("false") của Python.
    value = verdict.get("sufficient", False)
    sufficient = value is True or (isinstance(value, str) and value.lower().strip() == "true")
    action = verdict.get("action", "answer")
    if not isinstance(action, str) or action not in (*TOOLS, "answer"):
        action = "answer"
    if sufficient:
        action = "answer"

    # Phản hồi lỗi: dừng tìm kiếm có kiểm soát, không tự khẳng định đã đủ bằng chứng.
    return {"sufficient": sufficient,
            "missing": str(verdict.get("missing") or ("" if sufficient else "Insufficient or invalid verdict.")),
            "action": action, "arg": str(verdict.get("arg") or "")}


def answer(question: str, max_steps: int = 4) -> dict:
    """Điều phối vòng lặp tìm thêm ngữ cảnh rồi tạo câu trả lời.
    Bắt đầu bằng tìm kiếm question, sau đó tối đa max_steps lần đánh giá và gọi công cụ.
    Ghi nhận quyết định vào trace, gộp bằng chứng không trùng id và giới hạn ngữ cảnh.
    Dừng khi judge chọn answer, hết số bước, hoặc hành động không thêm bằng chứng mới.
    Cuối cùng gọi generate; nếu chưa đủ bằng chứng thì được phép từ chối trả lời.
    Trả về dict gồm answer, pages, steps, sufficient, trace, context_tokens.
    stop_reason giải thích vòng lặp dừng do quyết định, bị kẹt hay hết bước."""
    if max_steps < 0:
        raise ValueError("max_steps không được âm")
    evidence = {item["id"]: item for item in tool_search(question)}
    trace: list[dict] = []
    sufficient = False
    stop_reason = "max_steps"

    for _ in range(max_steps):
        verdict = judge(question, evidence, trace)
        step = {**verdict, "added": []}
        trace.append(step)
        sufficient = verdict["sufficient"]
        action, arg = verdict["action"], verdict["arg"].strip()
        if action == "answer":
            stop_reason = "answer"
            break
        if not arg:
            stop_reason = "stuck"
            break

        # Chỉ thêm id mới: hành động không có bằng chứng mới phải dừng.
        added = []
        for item in TOOLS[action](arg):
            if item["id"] not in evidence:
                evidence[item["id"]] = item
                added.append(item["id"])
        step["added"] = added
        if not added:
            stop_reason = "stuck"
            break

    # Cùng một hàm cắt ngữ cảnh được dùng cho judge và generator.
    # Nếu hết bước sau khi gọi tool, sufficient vẫn False vì chưa có đánh giá mới.
    context = _context(evidence)
    return {"answer": generate(question, context),
            "pages": list(dict.fromkeys(item["slug"] for item in evidence.values())),
            "steps": len(trace), "sufficient": sufficient, "trace": trace,
            "context_tokens": llm.approx_tokens(context), "stop_reason": stop_reason}


if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) or "Can I use the 3D view together with map mode?"
    out = answer(q)
    for i, t in enumerate(out["trace"], 1):
        print(f"step {i}: sufficient={t['sufficient']} -> {t['action']}({t['arg']})  missing: {t['missing'][:80]}")
    print("\n" + out["answer"])
    print("\npages:", ", ".join(out["pages"]))
    print(json.dumps({k: out[k] for k in ("steps", "sufficient", "context_tokens")}))
