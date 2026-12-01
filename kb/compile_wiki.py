"""Part 4 — Đọc tài liệu trước và biên soạn wiki theo chủ đề.
Luồng: ghi chú từng trang bằng model fast -> lọc trang gần trùng -> gom fact theo
22 chủ đề -> model strong viết bài có nguồn và mâu thuẫn -> lưu data/wiki.
Fact là một phát biểu độc lập; shingle là cụm từ liên tiếp dùng so độ giống.
page_notes tạo ghi chú, find_near_duplicates lọc lặp, compile_topic viết bài có nguồn.
Chạy thử: python -m kb.compile_wiki --limit 10; chạy đủ thì bỏ --limit."""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from functools import lru_cache

from . import config, llm
from .chunking import heading_chunks
from .crawl import load_pages
from .flat_rag import generate
from .retriever import BM25, Retriever, tokenize

# Danh sách chủ đề cố định giúp gắn nhãn nhất quán trên toàn corpus.
TOPICS = {
    "getting-started": "installing and importing Nexus, chart basics, architecture, first chart",
    "frameworks": "using Nexus with React, Angular, Vue, plain JavaScript; component references",
    "build-typescript": "Webpack, Rollup, TypeScript declarations, UMD and ESM bundles",
    "versions-upgrading": "upgrading, release cadence, deprecation process, alpha and beta features",
    "dependencies-security": "third-party libraries, runtime dependencies, security, obfuscation",
    "data-loading": "loading and merging data, serialize, data format, Neo4j",
    "layouts": "chart.layout, organic/sequential/radial layouts, arrangements",
    "combos": "combos, opening and closing combos, arrangements inside combos",
    "styling-fonts": "node, link and combo styling, fonts, font icons, right-to-left text",
    "events-interaction": "events, handlers, user interaction",
    "rendering-performance": "WebGL and canvas rendering, performance, resizing",
    "map-mode": "map mode, Leaflet, geographic positions",
    "3d-view": "3D view, camera, perspective",
    "export": "chart.export, PDF, PNG, JPEG and SVG export, image formats, CORS",
    "graph-analysis": "graph engine, centrality measures, neighbours, self links",
    "aggregate-links": "link aggregation, aggregate links API",
    "time": "time bar, time zones, handling time",
    "timeline-component": "Nexus Timeline essentials, entities, markers, heatmap, scales, time series, data, events",
    "timeline-migration": "migrating to Timeline 2.0, removed and replaced APIs",
    "accessibility": "accessibility, keyboard, screen readers",
    "troubleshooting": "troubleshooting, coding and testing tips, asynchronous JavaScript",
    "examples": "example applications and demos",
}

NOTES_SYSTEM = """You index one documentation page of the Graph Nexus JavaScript SDK.
Reply with one JSON object and nothing else:
{"summary": "<one sentence, at most 30 words>",
 "topics": ["<1 to 3 topic ids from the list>"],
 "facts": ["<atomic fact>", ...]}
Facts: at most 10, each one self-contained sentence that names its subject (write "PDF export needs no
dependency", not "It needs none"). Keep exact API names, option names, defaults, version numbers,
limitations and requirements. Copy claims faithfully even if they look wrong."""

COMPILE_SYSTEM = """You maintain a compiled wiki about the Graph Nexus JavaScript SDK.
Write one markdown article for the given topic, using ONLY the facts provided. Every bullet ends with
its source slug(s) in square brackets, e.g. [graph-nexus-features-pdf-export].
Structure:
# <Topic title>
<2-3 sentence overview>
## Key facts
- ...
## How to
- <short procedural notes, if the facts support any>
## Conflicts and caveats
- Compare facts from DIFFERENT pages. If two sources disagree (e.g. one says "no dependency", another
  says a library is required), write "CONFLICT: <claim A> [slug-a] vs <claim B> [slug-b]".
- Write "None found." if nothing disagrees.
## Related topics
- <topic ids>"""

NOTES_FILE = config.OUT / "page_notes.json"


# --- 1. Tạo ghi chú từng trang
def page_notes(page: dict) -> dict:
    """Dùng model fast tạo ghi chú cho một trang với NOTES_SYSTEM.
    Gửi title, slug, section, khoảng 6000 ký tự markdown đầu và danh sách TOPICS.
    Trả về summary, topics và facts (danh sách chuỗi). Chỉ chấp nhận topic trong TOPICS.
    Topic dự phòng là examples cho trang ví dụ, getting-started cho trang khác.
    Phản hồi JSON lỗi dùng giá trị dự phòng, không tự bịa fact."""
    prompt = (
        f"Allowed topics:\n{json.dumps(TOPICS, ensure_ascii=False)}\n\n"
        f"Title: {page['title']}\nSlug: {page['slug']}\n"
        f"Section: {page.get('section', '')}\n\nMarkdown:\n{page['markdown'][:6000]}"
    )
    raw = llm.chat(prompt, system=NOTES_SYSTEM, tier="fast", max_tokens=1200)
    notes = llm.parse_json(raw, default={})
    if not isinstance(notes, dict):
        notes = {}

    # Kiểm tra kiểu trước khi lọc để chuỗi không bị hiểu thành danh sách ký tự.
    candidates = notes.get("topics", [])
    topics = list(dict.fromkeys(
        t for t in candidates if isinstance(t, str) and t in TOPICS
    ))[:3] if isinstance(candidates, list) else []
    if not topics:
        topics = ["examples" if page.get("section") == "examples" else "getting-started"]
    candidates = notes.get("facts", [])
    facts = list(dict.fromkeys(
        fact.strip() for fact in candidates if isinstance(fact, str) and fact.strip()
    ))[:10] if isinstance(candidates, list) else []
    summary = notes.get("summary")
    if not isinstance(summary, str) or not summary.strip():
        summary = page["title"]
    return {"summary": " ".join(summary.split()[:30]), "topics": topics, "facts": facts}


def enrich(pages: list[dict]) -> dict[str, dict]:
    """Tạo ghi chú cho các trang chưa có trong out/page_notes.json bằng xử lý song song.
    Giữ lại ghi chú đã lưu để tránh gọi lại model; cập nhật file rồi trả về dict slug -> ghi chú
    chỉ cho các trang đầu vào."""
    cached = json.loads(NOTES_FILE.read_text()) if NOTES_FILE.exists() else {}
    todo = [p for p in pages if p["slug"] not in cached]
    if todo:
        print(f"  enriching {len(todo)} pages with {config.WORKERS} workers ...")
        for page, notes in zip(todo, llm.pmap(page_notes, todo)):
            cached[page["slug"]] = notes
        NOTES_FILE.write_text(json.dumps(cached, indent=1, ensure_ascii=False))
    return {p["slug"]: cached[p["slug"]] for p in pages}


# --- 2. Phát hiện trang gần trùng
def shingles(text: str, n: int = 5) -> set[str]:
    """Đổi văn bản thành tập các cụm n từ liên tiếp (mặc định 5 từ).
    Chuyển chữ thường, chỉ lấy chữ a-z và số; dùng tập để bỏ cụm trùng.
    Nếu không đủ n từ thì trả về tập rỗng; dùng để đo độ giống Jaccard."""
    words = re.findall(r"[a-z0-9]+", text.lower())
    return {" ".join(words[i:i + n]) for i in range(max(0, len(words) - n + 1))}


def find_near_duplicates(pages: list[dict], threshold: float = 0.5) -> dict[str, str]:
    """Tìm trang gần trùng bằng Jaccard trên shingle 5 từ.
    Chỉ so sánh trang khác section; xem là gần trùng khi độ giống >= threshold.
    Trả về dict slug_bản_sao -> slug_bản_chính; trong một cặp chọn slug đứng trước
    theo thứ tự từ điển làm bản chính. Không ánh xạ một bản chính sang trang khác.
    Mỗi bản sao phải giống trực tiếp bản chính, không suy diễn theo chuỗi bắc cầu."""
    if not 0 <= threshold <= 1:
        raise ValueError("threshold phải nằm trong [0, 1]")
    ordered = sorted(pages, key=lambda page: page["slug"])
    fingerprints = {page["slug"]: shingles(page["markdown"]) for page in ordered}
    duplicates: dict[str, str] = {}
    for i, canonical in enumerate(ordered):
        slug = canonical["slug"]
        if slug in duplicates:
            continue
        left = fingerprints[slug]
        if not left:
            continue
        for candidate in ordered[i + 1:]:
            other = candidate["slug"]
            if other in duplicates or canonical.get("section") == candidate.get("section"):
                continue
            right = fingerprints[other]
            if not right:
                continue
            similarity = len(left & right) / len(left | right)
            if similarity >= threshold:
                duplicates[other] = slug
    return duplicates


# --- 3. Biên soạn wiki
def compile_topic(topic: str, member_facts: list[tuple[str, str]], related_facts: list[tuple[str, str]],
                  duplicates: list[tuple[str, str]]) -> str:
    """Dùng model strong và COMPILE_SYSTEM viết một bài wiki cho topic.
    member_facts và related_facts gồm các cặp (slug, fact); nhóm related đến từ trang
    không gắn topic này, giúp phát hiện mâu thuẫn giữa các trang.
    duplicates gồm các cặp (bản_sao, bản_chính). Trả về bài Markdown có nguồn [slug]
    và dòng CONFLICT: khi nguồn bất đồng; chất lượng cần kiểm chứng ở trang gốc."""
    # Giữ nguồn ngay cạnh từng fact; không gộp các khẳng định bất đồng thành một ý.
    members = "\n".join(f"[{slug}] {fact}" for slug, fact in member_facts)
    related = "\n".join(f"[{slug}] {fact}" for slug, fact in related_facts)
    duplicate_notes = "\n".join(f"[{dup}] duplicate of [{canonical}]" for dup, canonical in duplicates)
    prompt = (
        f"Topic: {topic}\nDescription: {TOPICS[topic]}\n\n"
        f"Member facts:\n{members or '(none)'}\n\n"
        f"Related facts from other topics:\n{related or '(none)'}\n\n"
        f"Near-duplicate pages (metadata, not additional facts):\n{duplicate_notes or '(none)'}\n\n"
        "Compare claims across source pages. Keep source citations and explicitly mark conflicts."
    )
    return llm.chat(prompt, system=COMPILE_SYSTEM, tier="strong", max_tokens=2500).strip()


def build(limit: int | None = None) -> dict:
    """Điều phối biên dịch wiki: đọc trang -> ghi chú -> phát hiện gần trùng -> gom chủ đề.
    Tìm thêm fact khác chủ đề bằng BM25 rồi biên dịch các bài song song.
    Xóa các file .md wiki cũ, ghi bài mới, index.md và _lint.md tổng hợp mâu thuẫn.
    Trả về thống kê token, chi phí, số trang/chủ đề. Có limit chỉ là chạy thử:
    wiki bị thay bằng dữ liệu giới hạn và chi phí không được ghi vào index_costs.json."""
    pages = load_pages()[:limit] if limit else load_pages()
    llm.reset_usage()
    notes = enrich(pages)
    dup = find_near_duplicates(pages)
    print(f"  {len(dup)} near-duplicate pages (e.g. {next(iter(dup.items()), None)})")

    # Lập chỉ mục mọi fact không thuộc trang bản sao để tìm thông tin xuyên chủ đề
    all_facts = [(slug, f) for slug, n in notes.items() if slug not in dup for f in n["facts"]]
    fact_index = BM25([tokenize(f) for _, f in all_facts])

    by_topic: dict[str, list[str]] = defaultdict(list)
    for slug, n in notes.items():
        for t in n["topics"]:
            by_topic[t].append(slug)

    jobs = []
    for topic, slugs in sorted(by_topic.items()):
        members = [(s, f) for s in slugs if s not in dup for f in notes[s]["facts"]]
        query = tokenize(TOPICS[topic] + " " + " ".join(f for _, f in members)[:1500])
        related = [all_facts[i] for i, _ in fact_index.top(query, 40) if all_facts[i][0] not in slugs][:15]
        dups = [(d, c) for d, c in dup.items() if d in slugs or c in slugs]
        jobs.append((topic, members, related, dups))
    print(f"  compiling {len(jobs)} topic articles ...")
    articles = llm.pmap(lambda job: compile_topic(*job), jobs)

    for old in config.WIKI_DIR.glob("*.md"):
        old.unlink()
    lint = []
    for (topic, *_), text in zip(jobs, articles):
        (config.WIKI_DIR / f"{topic}.md").write_text(text + "\n", encoding="utf-8")
        lint += [f"- **{topic}**: {line.lstrip('- ').strip()}" for line in text.splitlines()
                 if "CONFLICT" in line.upper() and line.lstrip().startswith("-")]
    index = ["# Graph Nexus wiki — index", "", "## Topics", ""]
    index += [f"- [{t}]({t}.md) — {TOPICS[t]} ({len(by_topic[t])} pages)" for t in sorted(by_topic)]
    index += ["", "## Pages", ""]
    index += [f"- {s}: {n['summary']} (topics: {', '.join(n['topics'])})"
              + (f" — duplicate of {dup[s]}" if s in dup else "") for s, n in sorted(notes.items())]
    (config.WIKI_DIR / "index.md").write_text("\n".join(index) + "\n", encoding="utf-8")
    (config.WIKI_DIR / "_lint.md").write_text("# Lint: conflicts found while compiling\n\n"
                                              + ("\n".join(lint) or "None found.") + "\n", encoding="utf-8")
    u = llm.reset_usage()
    stats = {"pages": len(pages), "topics": len(jobs), "duplicates": len(dup), "conflict_lines": len(lint),
             "calls": u.calls, "input_tokens": u.input_tokens, "output_tokens": u.output_tokens,
             "llm_seconds": round(u.seconds, 1), "cost_usd": round(u.cost_usd(), 4)}
    if limit:
        print(f"  WARNING: data/wiki now covers only {len(pages)} pages (smoke test, cost not recorded). "
              "Run `python -m kb.compile_wiki` without --limit before the benchmark.")
    else:
        _save_index_cost("wiki", stats)
    return stats


def _save_index_cost(name: str, stats: dict) -> None:
    """Đọc out/index_costs.json nếu đã có, cập nhật thống kê cho name rồi ghi lại.
    Giữ các mục khác (ví dụ wiki hoặc graph) để tổng hợp chi phí index một lần."""
    path = config.OUT / "index_costs.json"
    data = json.loads(path.read_text()) if path.exists() else {}
    data[name] = stats
    path.write_text(json.dumps(data, indent=2))


# --- 4. Hỏi đáp trên wiki
@lru_cache(maxsize=1)
def _wiki_retriever() -> Retriever:
    """Tạo và lưu trong bộ nhớ bộ tìm kiếm BM25 trên các bài wiki đã biên dịch.
    Bỏ index.md và file bắt đầu bằng _. Đọc tiêu đề, chia theo heading; tắt embedding.
    Nếu chưa có bài wiki thì báo cần chạy compile_wiki trước."""
    pages = []
    for path in sorted(config.WIKI_DIR.glob("*.md")):
        if path.name.startswith("_") or path.name == "index.md":
            continue
        text = path.read_text(encoding="utf-8")
        title = (re.search(r"^# (.+)$", text, re.M) or [None, path.stem])[1]
        pages.append({"slug": f"wiki:{path.stem}", "title": title, "section": "wiki", "markdown": text})
    if not pages:
        raise SystemExit("data/wiki is empty: run `python -m kb.compile_wiki` first")
    return Retriever([c for p in pages for c in heading_chunks(p)], use_embeddings=False)


def answer(question: str, k: int = 6) -> dict:
    """Tìm k chunk trong wiki, ghép ngữ cảnh rồi gọi generate trả lời question.
    Trích slug trang gốc trong ngữ cảnh để đo recall với corpus ban đầu.
    Trả về answer, pages (nguồn gốc), wiki_pages (bài wiki), context_tokens ước lượng."""
    chunks = _wiki_retriever().search(question, k)
    context = "\n\n".join(f"[{c['slug']}] {c['text']}" for c in chunks)
    known = {p["slug"] for p in load_pages()}
    cited = [s for s in re.findall(r"\[([a-z0-9][a-z0-9-]*)", context) if s in known]
    return {"answer": generate(question, context), "pages": list(dict.fromkeys(cited)),
            "wiki_pages": list(dict.fromkeys(c["slug"] for c in chunks)), "context_tokens": llm.approx_tokens(context)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, help="only the first N pages (smoke test)")
    ap.add_argument("--ask", help="answer a question from the compiled wiki")
    args = ap.parse_args()
    if args.ask:
        out = answer(args.ask)
        print(out["answer"], "\n\nwiki:", ", ".join(out["wiki_pages"]))
        sys.exit()
    print(json.dumps(build(args.limit), indent=2))
    print(f"Wrote {config.WIKI_DIR}/index.md, _lint.md and topic articles")
