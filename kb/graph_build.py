"""Part 5 — Dựng knowledge graph (đồ thị tri thức) theo ba lớp.
Node biểu diễn trang, symbol API hoặc thực thể; cạnh biểu diễn quan hệ có nguồn.
(a) deterministic: lấy từ metadata, không cần LLM.
(b) llm: trích triple (head, relation, tail), kiểm danh mục quan hệ và bằng chứng.
(c) derived: suy ra trang nhắc thực thể và các trang có thực thể chung.
Ba lớp bắt buộc và lớp similar tùy chọn đều đã triển khai.
Xuất out/graph.json, out/graph.graphml; lưu triple riêng để dùng lại.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from itertools import combinations

import networkx as nx

from . import config, llm
from .crawl import load_pages

ENTITY_TYPES = ["Feature", "Method", "Option", "Event", "Library", "Mode", "Component", "Value"]
RELATIONS = {
    "REQUIRES": "X needs Y to work (dependency, prerequisite, call order)",
    "CONFIGURED_BY": "X is controlled or enabled by option/method Y",
    "DEFAULT_IS": "the default value or behaviour of X is Y",
    "ALTERNATIVE_TO": "Y can be used instead of X",
    "REPLACED_BY": "X was removed or deprecated and Y replaces it",
    "INCOMPATIBLE_WITH": "X does not work together with Y, or is ignored while Y is active",
    "IGNORES": "X does not take Y into account",
    "PART_OF": "X is a sub-feature or component of Y",
}
TRIPLE_FILE = config.OUT / "triples.jsonl"

EXTRACT_SYSTEM = f"""You extract a knowledge graph from one page of the Graph Nexus JavaScript SDK docs.
Allowed entity types: {", ".join(ENTITY_TYPES)}.
Allowed relations (use ONLY these):
{chr(10).join(f"- {r}: {d}" for r, d in RELATIONS.items())}
Reply with a JSON array and nothing else. Each item:
{{"head": "...", "head_type": "...", "relation": "...", "tail": "...", "tail_type": "...",
  "evidence": "<verbatim quote from the page, at most 25 words>"}}
Rules: at most 12 triples, most important first. Use canonical names: API calls as written in the
docs without parentheses (chart.layout, GraphNexus.mode), options by name (selfLinks), features by
their page name (map mode, 3D view, PDF export). Skip anything not stated on the page."""


# --- Hàm hỗ trợ
def canon(name: str) -> str:
    """Chuẩn hóa tên thực thể để so khớp node: bỏ dấu nháy/backtick, phần ngoặc cuối,
    gộp khoảng trắng và chuyển chữ thường. Ví dụ Chart.layout() -> chart.layout.
    """
    name = re.sub(r"[`'\"]", "", name).strip()
    name = re.sub(r"\(.*?\)$", "", name).strip()
    return re.sub(r"\s+", " ", name).lower()


def evidence_ok(evidence: str, page_text: str, min_overlap: float = 0.7) -> bool:
    """Kiểm tra sơ bộ trích dẫn evidence có được hỗ trợ bởi page_text hay không.
    Bỏ khác biệt hoa thường/khoảng trắng; loại trích dẫn ngắn hơn 8 ký tự.
    Chấp nhận khi là chuỗi con chính xác hoặc tỷ lệ từ nằm trong trang >= min_overlap.
    Trả về bool. Đây là bộ lọc đơn giản, không chứng minh quan hệ được diễn giải đúng.
    """
    norm = lambda s: re.sub(r"\s+", " ", s.lower()).strip()
    ev, page = norm(evidence), norm(page_text)
    if len(ev) < 8:
        return False
    if ev in page:
        return True
    words = re.findall(r"[a-z0-9.]+", ev)
    page_words = set(re.findall(r"[a-z0-9.]+", page))
    return bool(words) and sum(w in page_words for w in words) / len(words) >= min_overlap


# --- (a) Lớp lấy trực tiếp từ metadata
def deterministic_layer(g: nx.MultiDiGraph, pages: list[dict]) -> None:
    """Thêm node và cạnh từ metadata, không gọi LLM; sửa trực tiếp g.
    Node: page:<slug>, section:<name>, sym:<Chart.load>, obj:<Chart>.
    Thuộc tính node gồm type, label; trang có thêm title, section.
    Cạnh gồm IN_SECTION, NEXT, LINKS_TO, MENTIONS, MEMBER_OF; thuộc tính relation,
    layer="deterministic", source (slug hoặc api). NEXT/LINKS_TO chỉ trỏ đến trang có trong pages.
    Không trả về đồ thị mới; khóa cạnh theo quan hệ để tránh lặp khi gọi lại.
    """
    known = {page["slug"] for page in pages}
    # Tạo mọi node trang trước để các cạnh chỉ trỏ đến trang có metadata đầy đủ.
    for page in pages:
        g.add_node(f"page:{page['slug']}", type="Page", label=page["title"],
                   title=page["title"], section=page.get("section", ""))
    for page in pages:
        slug = page["slug"]
        node = f"page:{slug}"
        section = page.get("section", "")
        section_node = f"section:{section}"
        g.add_node(section_node, type="Section", label=section)
        g.add_edge(node, section_node, key="IN_SECTION", relation="IN_SECTION",
                   layer="deterministic", source=slug)
        # NEXT và LINKS_TO có thể cùng nối một cặp trang nhưng là hai quan hệ khác nhau.
        targets = [("NEXT", page.get("next", ""))]
        targets.extend(("LINKS_TO", target) for target in page.get("links", []))
        for relation, target in targets:
            if target in known:
                g.add_edge(node, f"page:{target}", key=relation, relation=relation,
                           layer="deterministic", source=slug)
        for symbol in set(page.get("symbols", [])):
            symbol_node = f"sym:{symbol}"
            g.add_node(symbol_node, type="Symbol", label=symbol)
            g.add_edge(node, symbol_node, key="MENTIONS", relation="MENTIONS",
                       layer="deterministic", source=slug)
            # Chart.load thuộc object Chart; symbol không có dấu chấm không cần object riêng.
            if "." in symbol:
                owner = symbol.split(".", 1)[0]
                owner_node = f"obj:{owner}"
                g.add_node(owner_node, type="Object", label=owner)
                g.add_edge(symbol_node, owner_node, key="MEMBER_OF", relation="MEMBER_OF",
                           layer="deterministic", source="api")


# --- (b) Lớp trích bằng LLM
def extract_triples(page: dict) -> list[dict]:
    """Dùng model strong với EXTRACT_SYSTEM trích quan hệ từ một trang.
    Trả về danh sách triple hợp lệ: relation thuộc RELATIONS, head/tail không rỗng,
    evidence_ok đạt. Chuẩn hóa loại thực thể không biết thành Feature; gắn source là slug.
    JSON lỗi hoặc không phải mảng trả về danh sách rỗng.
    """
    prompt = (f"Title: {page['title']}\nSlug: {page['slug']}\n"
              f"Section: {page.get('section', '')}\n\nMarkdown:\n{page['markdown']}")
    raw = llm.chat(prompt, system=EXTRACT_SYSTEM, tier="strong", max_tokens=3000)
    candidates = llm.parse_json(raw, default=[])
    if not isinstance(candidates, list):
        return []
    valid = []
    for triple in candidates:
        if not isinstance(triple, dict):
            continue
        head, tail = triple.get("head"), triple.get("tail")
        relation, evidence = triple.get("relation"), triple.get("evidence")
        if not isinstance(head, str) or not isinstance(tail, str) or not canon(head) or not canon(tail):
            continue
        if not isinstance(relation, str) or relation not in RELATIONS:
            continue
        if not isinstance(evidence, str) or not evidence_ok(evidence, page["markdown"]):
            continue
        # Loại không thuộc ontology dùng Feature theo hợp đồng hàm của lab.
        head_type, tail_type = triple.get("head_type"), triple.get("tail_type")
        valid.append({"head": head.strip(), "head_type": head_type if head_type in ENTITY_TYPES else "Feature",
                      "relation": relation, "tail": tail.strip(),
                      "tail_type": tail_type if tail_type in ENTITY_TYPES else "Feature",
                      "evidence": evidence.strip(), "source": page["slug"]})
    return valid


def llm_layer(g: nx.MultiDiGraph, pages: list[dict]) -> list[dict]:
    """Nạp triple đã lưu và tìm các trang chưa xử lý để gọi extract_triples song song.
    Ghi triple vào out/triples.jsonl và danh sách trang đã xử lý vào triples_done.json.
    Thêm node/cạnh ngữ nghĩa vào g; tái dùng node Symbol nếu tên chuẩn hóa trùng nhau.
    Trả về toàn bộ triple của các trang đầu vào. Có thể gọi API và ghi file.
    """
    cached: dict[str, list] = {}
    if TRIPLE_FILE.exists():
        for line in TRIPLE_FILE.read_text().splitlines():
            row = json.loads(line)
            cached.setdefault(row["source"], []).append(row)
        done = set(json.loads((config.OUT / "triples_done.json").read_text())) \
            if (config.OUT / "triples_done.json").exists() else set(cached)
    else:
        done = set()
    todo = [p for p in pages if p["slug"] not in done]
    if todo:
        print(f"  extracting triples from {len(todo)} pages with {config.WORKERS} workers ...")
        with TRIPLE_FILE.open("a") as f:
            for page, triples in zip(todo, llm.imap(extract_triples, todo)):
                cached[page["slug"]] = triples
                done.add(page["slug"])
                for t in triples:
                    f.write(json.dumps(t, ensure_ascii=False) + "\n")
        (config.OUT / "triples_done.json").write_text(json.dumps(sorted(done)))
    symbols = {canon(d["label"]): n for n, d in g.nodes(data=True) if d.get("type") == "Symbol"}
    triples = [t for p in pages for t in cached.get(p["slug"], [])]
    for t in triples:
        ids = []
        for name, typ in ((t["head"], t["head_type"]), (t["tail"], t["tail_type"])):
            key = canon(name)
            node = symbols.get(key) or f"ent:{key}"     # Tái dùng node API Symbol nếu tên chuẩn hóa khớp
            if node not in g:
                g.add_node(node, type=typ, label=name)
            ids.append(node)
        g.add_edge(ids[0], ids[1], relation=t["relation"], layer="llm", source=t["source"], evidence=t["evidence"])
    return triples


# --- (c) Lớp suy ra từ dữ liệu có sẵn
def derived_layer(g: nx.MultiDiGraph, min_shared: int = 2) -> None:
    """Thêm cạnh suy ra từ đồ thị hiện có, dùng layer="derived".
    Từ mỗi cạnh LLM, nối cả hai thực thể đến trang nguồn bằng MENTIONED_IN;
    chỉ tạo một cạnh cho mỗi cặp thực thể/trang.
    Hai trang chung ít nhất min_shared hàng xóm Symbol/Entity có cạnh RELATED hai chiều,
    weight là số hàng xóm chung. Sửa trực tiếp g; không gọi API.
    """
    if min_shared < 1:
        raise ValueError("min_shared phải ít nhất bằng 1")
    # Duyệt bản sao vì thêm cạnh ngay trong vòng duyệt sẽ làm đổi kích thước đồ thị.
    for u, v, data in list(g.edges(data=True)):
        if data.get("layer") != "llm":
            continue
        source = data.get("source", "")
        page_node = f"page:{source}"
        if page_node not in g or g.nodes[page_node].get("type") != "Page":
            continue
        for entity in {u, v}:
            g.add_edge(entity, page_node, key="MENTIONED_IN", relation="MENTIONED_IN",
                       layer="derived", source=source)

    # Đảo chỉ mục: thực thể -> tập trang nhắc nó, từ metadata và triple LLM.
    entity_pages: dict[str, set[str]] = defaultdict(set)
    for u, v, data in g.edges(data=True):
        if data.get("relation") == "MENTIONS":
            page_node, entity = u, v
        elif data.get("relation") == "MENTIONED_IN":
            page_node, entity = v, u
        else:
            continue
        if g.nodes[page_node].get("type") == "Page" and g.nodes[entity].get("type") in ["Symbol", *ENTITY_TYPES]:
            entity_pages[entity].add(page_node)

    # Mỗi thực thể chỉ đóng góp một lần cho một cặp trang, dù có nhiều cạnh bằng chứng.
    shared = Counter(pair for pages in entity_pages.values() for pair in combinations(sorted(pages), 2))
    for (left, right), weight in shared.items():
        if weight >= min_shared:
            for u, v in ((left, right), (right, left)):
                g.add_edge(u, v, key="RELATED", relation="RELATED", layer="derived",
                           weight=weight, source="derived")


# --- Mở rộng: lớp thực thể tương tự
def similar_layer(g: nx.MultiDiGraph, min_jaccard: float = 0.5, min_pages: int = 3) -> int:
    """Nối hai Symbol/Entity cùng loại bằng SIMILAR_TO hai chiều.
    Mỗi thực thể phải xuất hiện trên ít nhất min_pages trang; Jaccard hai tập trang >= min_jaccard.
    Tập trang lấy từ cạnh MENTIONS đi vào và MENTIONED_IN đi ra.
    Cạnh có layer="similar", source="similar", weight làm tròn Jaccard tới 2 số lẻ.
    Trả về số cặp tương tự (mỗi cặp tạo 2 cạnh). Chỉ chạy khi bật --similar; không có test chấm phần này.
    """
    if not 0 <= min_jaccard <= 1:
        raise ValueError("min_jaccard phải nằm trong [0, 1]")
    if min_pages < 1:
        raise ValueError("min_pages phải ít nhất bằng 1")

    # Lấy tập trang riêng biệt, không đếm số cạnh hoặc số lần nhắc lại thực thể.
    page_sets: dict[str, set[str]] = defaultdict(set)
    for u, v, data in g.edges(data=True):
        if data.get("relation") == "MENTIONS":
            entity, page = v, u
        elif data.get("relation") == "MENTIONED_IN":
            entity, page = u, v
        else:
            continue
        if g.nodes[page].get("type") == "Page" and g.nodes[entity].get("type") in ["Symbol", *ENTITY_TYPES]:
            page_sets[entity].add(page)

    by_type: dict[str, list[str]] = defaultdict(list)
    for entity, pages in page_sets.items():
        if len(pages) >= min_pages:
            by_type[g.nodes[entity]["type"]].append(entity)

    # Làm mới riêng lớp similar để gọi lại với ngưỡng khác không để sót cạnh cũ.
    stale = [(u, v, key) for u, v, key, data in g.edges(keys=True, data=True)
             if data.get("layer") == "similar" and data.get("relation") == "SIMILAR_TO"]
    g.remove_edges_from(stale)
    pairs = 0
    for entities in by_type.values():
        for left, right in combinations(sorted(entities), 2):
            a, b = page_sets[left], page_sets[right]
            similarity = len(a & b) / len(a | b)
            if similarity >= min_jaccard:
                pairs += 1
                for u, v in ((left, right), (right, left)):
                    g.add_edge(u, v, key="SIMILAR_TO", relation="SIMILAR_TO",
                               layer="similar", weight=round(similarity, 2), source="similar")
    return pairs


# --- Dựng và lưu đồ thị
def build(use_llm: bool = True, limit: int | None = None,
          similar: bool = False) -> tuple[nx.MultiDiGraph, dict]:
    """Dựng MultiDiGraph theo thứ tự deterministic -> LLM nếu bật -> derived -> similar nếu bật.
    Đọc tối đa limit trang khi chạy thử; lưu đồ thị và trả về (g, stats).
    Chỉ ghi chi phí index graph khi dùng LLM trên toàn bộ corpus. Nếu mọi triple đã có trên đĩa,
    giữ chi phí trích trước đó. Chạy limit vẫn ghi đè file đồ thị bằng bản giới hạn.
    """
    pages = load_pages()[:limit] if limit else load_pages()
    g = nx.MultiDiGraph()
    llm.reset_usage()
    deterministic_layer(g, pages)
    if use_llm:
        llm_layer(g, pages)
    derived_layer(g)
    if similar:
        similar_layer(g)
    u = llm.reset_usage()
    save(g)
    stats = {"nodes": g.number_of_nodes(), "edges": g.number_of_edges(),
             "node_types": dict(Counter(d.get("type") for _, d in g.nodes(data=True)).most_common()),
             "relations": dict(Counter(d["relation"] for *_, d in g.edges(data=True)).most_common()),
             "calls": u.calls, "input_tokens": u.input_tokens, "output_tokens": u.output_tokens,
             "llm_seconds": round(u.seconds, 1), "cost_usd": round(u.cost_usd(), 4)}
    if use_llm and not limit:
        from .compile_wiki import _save_index_cost
        if not u.calls:                     # Nếu dùng toàn bộ triple đã lưu, giữ chi phí
            prev = _load_index_costs().get("graph", {})          # đã ghi ở lần trích triple trước đó
            stats.update({k: prev[k] for k in ("calls", "input_tokens", "output_tokens", "llm_seconds", "cost_usd")
                          if k in prev})
        _save_index_cost("graph", stats)
    if limit:
        print(f"  WARNING: out/graph.json now holds only {len(pages)} pages (smoke test, cost not recorded). "
              "Run `python -m kb.graph_build` without --limit before graph_rag or the benchmark.")
    return g, stats


def _load_index_costs() -> dict:
    """Đọc thống kê chi phí từ out/index_costs.json; chưa có file thì trả về dict rỗng.
    """
    path = config.OUT / "index_costs.json"
    return json.loads(path.read_text()) if path.exists() else {}


# JSON node-link mặc định dùng source/target cho đầu mút cạnh, dễ đè source là slug nguồn.
# Đổi đầu mút sang from/to để giữ nguyên nguồn của quan hệ khi lưu và đọc lại.
_ENDPOINTS = {"source": "from", "target": "to"}


def save(g: nx.MultiDiGraph) -> None:
    """Lưu g thành out/graph.json và out/graph.graphml.
    Trong JSON, đầu mút cạnh dùng from/to để không đè thuộc tính source là trang nguồn.
    Với GraphML, chuyển thuộc tính thành chuỗi để xuất sang phần mềm xem đồ thị.
    """
    data = nx.node_link_data(g, edges="edges", **_ENDPOINTS)
    (config.OUT / "graph.json").write_text(json.dumps(data, ensure_ascii=False))
    flat = nx.MultiDiGraph()
    for n, d in g.nodes(data=True):
        flat.add_node(n, **{k: str(v) for k, v in d.items()})
    for u, v, d in g.edges(data=True):
        flat.add_edge(u, v, **{k: str(v_) for k, v_ in d.items()})
    nx.write_graphml(flat, config.OUT / "graph.graphml")


def load() -> nx.MultiDiGraph:
    """Đọc out/graph.json thành đồ thị có hướng, cho phép nhiều cạnh giữa hai node.
    Báo lỗi nếu chưa có file hoặc file dùng định dạng cũ làm mất trang nguồn của cạnh.
    """
    path = config.OUT / "graph.json"
    if not path.exists():
        raise SystemExit("out/graph.json missing: run `python -m kb.graph_build` first")
    data = json.loads(path.read_text())
    if data["edges"] and "from" not in data["edges"][0]:
        raise SystemExit("out/graph.json uses the old format, which lost each edge's source page: rerun "
                         "`python -m kb.graph_build` (extracted triples are cached, so no new LLM calls)")
    return nx.node_link_graph(data, directed=True, multigraph=True, edges="edges", **_ENDPOINTS)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-llm", action="store_true", help="deterministic + derived layers only")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--similar", action="store_true", help="stretch: add SIMILAR_TO edges")
    args = ap.parse_args()
    _, stats = build(use_llm=not args.no_llm, limit=args.limit, similar=args.similar)
    print(json.dumps(stats, indent=2))
