"""Dựng graph bằng API thật và giữ phản hồi gốc để kiểm tra bộ lọc triple.

python -m tools.experiment_graph --limit 10
python -m tools.experiment_graph
Bản thử lưu riêng, không ghi đè graph đầy đủ.
"""
import argparse
import contextlib
import io
import json
import os
import threading
from collections import Counter
from pathlib import Path

from kb import config, graph_build as graph, llm
from kb.crawl import load_pages


def audit(raw_dir: Path, pages: list[dict]) -> dict:
    """Phân loại lỗi theo cùng thứ tự lọc của extract_triples; giữ mẫu lỗi để kiểm tra."""
    counts = Counter()
    rejected = []
    for page in pages:
        path = raw_dir / (page["slug"] + ".json")
        if not path.exists():
            counts["missing_raw_pages"] += 1
            continue
        text = json.loads(path.read_text(encoding="utf-8"))["response"]
        triples = llm.parse_json(text, default=None)
        if not isinstance(triples, list):
            counts["invalid_json_pages"] += 1
            continue
        for triple in triples:
            counts["candidates"] += 1
            reason = None
            if not isinstance(triple, dict):
                reason = "invalid_structure"
            else:
                head, tail = triple.get("head"), triple.get("tail")
                relation, evidence = triple.get("relation"), triple.get("evidence")
                if not isinstance(head, str) or not isinstance(tail, str) or not graph.canon(head) or not graph.canon(tail):
                    reason = "invalid_structure"
                elif not isinstance(relation, str) or relation not in graph.RELATIONS:
                    reason = "invalid_ontology"
                elif not isinstance(evidence, str) or not graph.evidence_ok(evidence, page["markdown"]):
                    reason = "invalid_evidence"
            if reason:
                counts[reason] += 1
                rejected.append({"source": page["slug"], "reason": reason, "triple": triple})
            else:
                counts["accepted"] += 1
                for field in ("head_type", "tail_type"):
                    if triple.get(field) not in graph.ENTITY_TYPES:
                        counts["types_defaulted_to_feature"] += 1
    return {"counts": dict(counts), "rejected": rejected}


def main():
    """Chạy build, ghi tiến độ an toàn và lưu thống kê lớp, loại, chi phí, lỗi lọc."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.limit is not None and args.limit <= 0:
        raise SystemExit("limit phải lớn hơn 0")
    if config.LLM_PROVIDER == "stub":
        raise SystemExit("Cần provider thật")
    label = f"smoke_{args.limit}" if args.limit else "full"
    original_out = config.OUT
    if args.limit:
        config.OUT = original_out / f"part5_{label}"
        config.OUT.mkdir(exist_ok=True)
    graph.TRIPLE_FILE = config.OUT / "triples.jsonl"
    if graph.TRIPLE_FILE.exists():
        raise SystemExit("Đã có triples.jsonl; không tự trộn lượt đo mới với dữ liệu cũ.")
    raw_dir = config.OUT / "part5_raw"
    raw_dir.mkdir(exist_ok=True)
    pages = load_pages()[:args.limit] if args.limit else load_pages()
    os.environ["LLM_NO_CACHE"] = "1"
    original_chat = llm.chat
    lock = threading.Lock()
    completed = 0

    def recorded_chat(prompt, **kwargs):
        """Lưu phản hồi trích triple nguyên bản, không ghi key hay lỗi từ provider."""
        nonlocal completed
        response = original_chat(prompt, **kwargs)
        if kwargs.get("system") == graph.EXTRACT_SYSTEM:
            slug = prompt.split("Slug: ", 1)[1].splitlines()[0]
            (raw_dir / (slug + ".json")).write_text(json.dumps({"source": slug, "response": response}, ensure_ascii=False, indent=2), encoding="utf-8")
            with lock:
                completed += 1
                if completed % 10 == 0 or completed == len(pages):
                    print(f"Extracted {completed}/{len(pages)} pages", file=progress_stream, flush=True)
        return response

    import sys
    progress_stream = sys.stdout
    llm.chat = recorded_chat
    print(f"Graph {label}: {len(pages)} pages, model={config.MODEL_STRONG}, fresh API", flush=True)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            g, stats = graph.build(limit=args.limit)
    except Exception as exc:
        print(f"Failed: {type(exc).__name__}; no provider error payload logged.", flush=True)
        raise SystemExit(1)
    finally:
        llm.chat = original_chat
    stats.update({"provider": config.LLM_PROVIDER, "model_strong": config.MODEL_STRONG,
                  "reasoning_effort": os.getenv("OPENAI_REASONING_EFFORT"), "prices": config.PRICE,
                  "fresh_api": True})
    result = {"stats": stats, "pages": len(pages), "limit": args.limit,
              "edges_by_layer": dict(Counter(d["layer"] for *_, d in g.edges(data=True))),
              "nodes_by_prefix": dict(Counter(n.split(":", 1)[0] for n in g.nodes)),
              "audit": audit(raw_dir, pages)}
    (original_out / f"part5_{label}_run.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    if not args.limit:
        from kb.compile_wiki import _save_index_cost
        _save_index_cost("graph", stats)
    print(json.dumps({key:value for key,value in result.items() if key != "audit"}, ensure_ascii=False, indent=2), flush=True)
    print('Audit:', result['audit']['counts'], flush=True)


if __name__ == "__main__":
    main()
