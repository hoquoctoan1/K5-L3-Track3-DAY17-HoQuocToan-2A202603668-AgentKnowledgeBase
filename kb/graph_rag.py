"""Part 6 — GraphRAG cục bộ: tìm và đi theo quan hệ trong đồ thị để lấy ngữ cảnh.
seeds chọn node bắt đầu; expand duyệt hàng xóm; textualize đổi quan hệ thành văn bản.
Hub là node nối quá nhiều cạnh; hạn chế đi xuyên hub để tránh ngữ cảnh lan quá rộng.
hybrid bổ sung kết quả tìm kiếm chunk vào ngữ cảnh lấy từ đồ thị.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter, deque
from functools import lru_cache

from . import llm
from .flat_rag import generate
from .graph_build import ENTITY_TYPES, canon, load
from .retriever import get_retriever, tokenize

SKIP_RELATIONS = {"IN_SECTION", "NEXT", "MEMBER_OF"}   # Bỏ cạnh cấu trúc để tránh lan sang quá nhiều node không liên quan
HUB_DEGREE = 40                                        # Không đi tiếp qua node quá ngưỡng bậc này, trừ seed
MAX_FACTS = 40
MAX_PAGES = 6


@lru_cache(maxsize=1)
def graph():
    """Đọc đồ thị đã build từ đĩa; lru_cache giữ một bản trong bộ nhớ để tái dùng.
    """
    return load()


def _label(g, n: str) -> str:
    """Lấy nhãn dễ đọc của node n trong g; nếu chưa có label thì dùng chính id n.
    """
    return g.nodes[n].get("label", n)


# --- Chọn node khởi đầu
def seeds(question: str, g=None, k_pages: int = 3) -> list[str]:
    """Tìm node khởi đầu (seed) cho câu hỏi, ưu tiên tên cụ thể và bỏ trùng.
    Khớp nhãn chuẩn hóa của Symbol/Entity theo ranh giới từ; nhãn một từ cần dài >= 4 ký tự.
    Ưu tiên nhãn dài trước rồi bổ sung page:<slug> từ top k_pages chunk BM25.
    Nếu chưa truyền g thì dùng đồ thị được cache.
    """
    g = graph() if g is None else g
    query = canon(question)
    matched = []
    for node, data in g.nodes(data=True):
        if data.get("type") not in ["Symbol", *ENTITY_TYPES]:
            continue
        label = canon(data.get("label", ""))
        if not label or (len(label.split()) == 1 and len(label) < 4):
            continue
        if re.search(r"(?<!\w)" + re.escape(label) + r"(?!\w)", query):
            matched.append((node, label))
    out = [node for node, label in sorted(matched, key=lambda pair: (-len(pair[1]), pair[0]))]
    if k_pages > 0:
        out.extend(f"page:{hit['slug']}" for hit in get_retriever().search(question, k_pages)
                   if f"page:{hit['slug']}" in g)
    return list(dict.fromkeys(out))


# --- Mở rộng đồ thị
def expand(g, start: list[str], hops: int = 2) -> tuple[set[str], list[tuple]]:
    """Duyệt rộng (BFS) từ start tối đa hops bước, qua cả cạnh vào lẫn cạnh ra.
    Bỏ quan hệ trong SKIP_RELATIONS. Có thể tới hub có bậc > HUB_DEGREE nhưng
    không tiếp tục đi xuyên qua hub; seed là ngoại lệ luôn được mở rộng.
    Trả về (tập node đã tới, danh sách cạnh (u,v,data) đã đi qua không trùng).
    """
    if hops < 0:
        raise ValueError("hops không được âm")
    initial = list(dict.fromkeys(node for node in start if node in g))
    seed_set = set(initial)
    visited = set(initial)
    queue = deque((node, 0) for node in initial)
    edges = []
    seen_edges = set()
    while queue:
        node, depth = queue.popleft()
        if depth >= hops or (node not in seed_set and g.degree(node) > HUB_DEGREE):
            continue
        adjacent = list(g.out_edges(node, keys=True, data=True)) + list(g.in_edges(node, keys=True, data=True))
        for u, v, key, data in adjacent:
            if data.get("relation") in SKIP_RELATIONS:
                continue
            # Khóa cạnh phân biệt các quan hệ song song; cạnh vào/ra không được đếm hai lần.
            identity = (u, v, key)
            if identity not in seen_edges:
                seen_edges.add(identity)
                edges.append((u, v, data))
            neighbor = v if u == node else u
            if neighbor not in visited:
                visited.add(neighbor)
                queue.append((neighbor, depth + 1))
    return visited, edges


# --- Đổi quan hệ thành văn bản
def _edge_score(d: dict, question_tokens: set[str], g, u, v) -> float:
    """Chấm độ ưu tiên cho cạnh: lớp llm được điểm nền cao nhất, rồi derived, rồi lớp khác.
    Cộng thêm số token trong nhãn hai đầu mút trùng token câu hỏi; trả về điểm để xếp hạng fact.
    """
    words = set(tokenize(_label(g, u) + " " + _label(g, v)))
    return {"llm": 3.0, "derived": 1.0}.get(d.get("layer"), 0.5) + len(words & question_tokens)


def textualize(g, question: str, nodes: set[str], edges: list[tuple]) -> tuple[str, list[str]]:
    """Chuyển đồ thị con thành (chuỗi ngữ cảnh, danh sách slug nguồn).
    Giữ cạnh lớp llm và quan hệ RELATED/LINKS_TO/MENTIONS; xếp theo _edge_score,
    lấy tối đa MAX_FACTS. Mỗi dòng fact ghi head -[relation]-> tail, nguồn và evidence nếu có.
    Xếp các trang đã tới theo số fact được giữ trích dẫn chúng; lấy tối đa MAX_PAGES.
    Với mỗi trang, thêm chunk BM25 phù hợp nhất thuộc chính trang đó, định dạng [slug] text.
    pages gồm nguồn của fact và đoạn văn thực sự đưa vào ngữ cảnh để đo recall.
    """
    retriever = get_retriever()
    scores = retriever.bm25.scores(tokenize(question))
    # Chọn đoạn tốt nhất riêng cho từng trang, không lấy top chung rồi bỏ sót trang của graph.
    best = {}
    for chunk, score in zip(retriever.chunks, scores):
        slug = chunk["slug"]
        if slug not in best or score > best[slug][0]:
            best[slug] = (score, chunk)
    known = set(best)
    tokens = set(tokenize(question))
    facts = [(u, v, data) for u, v, data in edges
             if data.get("layer") == "llm" or data.get("relation") in {"RELATED", "LINKS_TO", "MENTIONS"}]
    facts.sort(key=lambda edge: (-_edge_score(edge[2], tokens, g, edge[0], edge[1]),
                                edge[0], edge[1], edge[2].get("relation", ""),
                                edge[2].get("source", ""), edge[2].get("evidence", "")))
    lines = []
    cited = []
    citations = Counter()
    for u, v, data in facts[:MAX_FACTS]:
        sources = [data["source"]] if data.get("source") in known else []
        # Cạnh suy ra không có một trang nguồn duy nhất: dùng các đầu mút Page.
        if not sources:
            sources = [node[5:] for node in (u, v) if node.startswith("page:") and node[5:] in known]
        sources = list(dict.fromkeys(sources))
        citations.update(sources)
        cited.extend(sources)
        source_text = " ".join(f"[{slug}]" for slug in sources)
        evidence = f" {json.dumps(data['evidence'], ensure_ascii=False)}" if data.get("evidence") else ""
        lines.append(f"{_label(g, u)} -[{data['relation']}]-> {_label(g, v)} {source_text}{evidence}")
    reached = [node[5:] for node in nodes if node.startswith("page:") and node[5:] in best]
    ranked_pages = sorted(reached, key=lambda slug: (-citations[slug], -best[slug][0], slug))[:MAX_PAGES]
    for slug in ranked_pages:
        lines.append(f"[{slug}] {best[slug][1]['text']}")
    return "\n\n".join(lines), list(dict.fromkeys(cited + ranked_pages))


# --- Tạo câu trả lời
def answer(question: str, hops: int = 2, hybrid: bool = False) -> dict:
    """Trả lời bằng GraphRAG: chọn seed -> mở rộng -> chuyển thành văn bản -> generate.
    hybrid=True bổ sung từ top-4 chunk flat những chunk thuộc trang chưa có trong pages.
    Trả về answer, pages, tối đa 10 seed để xem nhanh, kích thước đồ thị con và token ngữ cảnh.
    """
    g = graph()
    start = seeds(question, g)
    nodes, edges = expand(g, start, hops)
    context, pages = textualize(g, question, nodes, edges)
    if hybrid:
        extra = [c for c in get_retriever().search(question, 4) if c["slug"] not in pages]
        context += "\n\n" + "\n\n".join(f"[{c['slug']}] {c['text']}" for c in extra)
        pages += list(dict.fromkeys(c["slug"] for c in extra))
    return {"answer": generate(question, context), "pages": pages, "seeds": start[:10],
            "subgraph": {"nodes": len(nodes), "edges": len(edges)},
            "context_tokens": llm.approx_tokens(context)}


def related(entity: str, g=None) -> list[str]:
    """Tìm thực thể có nhãn chuẩn hóa khớp entity rồi liệt kê mọi cạnh lớp llm đi vào/ra.
    Trả về danh sách chuỗi quan hệ kèm nguồn, đã bỏ trùng và sắp xếp; dùng khám phá đồ thị.
    """
    g = g or graph()
    key = canon(entity)
    nodes = [n for n, d in g.nodes(data=True) if canon(d.get("label", "")) == key]
    out = []
    for n in nodes:
        for u, v, d in list(g.out_edges(n, data=True)) + list(g.in_edges(n, data=True)):
            if d.get("layer") == "llm":
                out.append(f"{_label(g, u)} -[{d['relation']}]-> {_label(g, v)}  [{d['source']}]")
    return sorted(set(out))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="*")
    ap.add_argument("--related")
    ap.add_argument("--hybrid", action="store_true")
    args = ap.parse_args()
    if args.related:
        print("\n".join(related(args.related)) or "(no semantic edges: did you build with the LLM layer?)")
    else:
        q = " ".join(args.question) or "Can I use the 3D view together with map mode?"
        out = answer(q, hybrid=args.hybrid)
        print(out["answer"], "\n\npages:", ", ".join(out["pages"]))
        print("seeds:", out["seeds"], "| subgraph:", out["subgraph"])
