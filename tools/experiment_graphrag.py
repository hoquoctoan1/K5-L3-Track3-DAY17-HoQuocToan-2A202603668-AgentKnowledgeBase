"""Thí nghiệm Part 6: q11 với flat, graph, hybrid và graph bỏ hub cut-off."""
import contextlib
from dataclasses import asdict
import io
import json
import os
import time

from kb import config, flat_rag, graph_rag as gr, llm


def main():
    """Gọi API mới, lưu nguồn, đồ thị con và câu trả lời để so sánh có thể kiểm tra."""
    qs = json.loads((config.DATA / "questions.json").read_text(encoding="utf-8"))
    q = next(row for row in qs if row["id"] == "q11")
    if config.LLM_PROVIDER == "stub":
        raise SystemExit("Cần provider thật")
    os.environ["LLM_NO_CACHE"] = "1"
    config.EMBED_MODEL = ""
    g = gr.graph()
    default_cutoff = gr.HUB_DEGREE
    data = {"question": q["question"], "gold_pages": q["gold_pages"],
            "model": config.MODEL_STRONG, "fresh_api": True, "hops": 2,
            "max_facts": gr.MAX_FACTS, "max_passage_pages": gr.MAX_PAGES,
            "default_hub_degree": default_cutoff, "results": {}}
    path = config.OUT / "part6_experiment.json"
    if path.exists():
        raise SystemExit("Đã có part6_experiment.json; không tự ghi đè lượt trước.")
    for name in ("flat", "graph", "graph_no_hub", "hybrid"):
        gr.HUB_DEGREE = max(dict(g.degree()).values()) + 1 if name == "graph_no_hub" else default_cutoff
        print(f"Running {name}, cutoff={gr.HUB_DEGREE}", flush=True)
        details = {}
        if name != "flat":
            start = gr.seeds(q["question"], g)
            nodes, edges = gr.expand(g, start)
            context, pages = gr.textualize(g, q["question"], nodes, edges)
            details = {"seed_nodes": start, "reached_nodes": sorted(nodes),
                       "reached_pages": sorted(node[5:] for node in nodes if node.startswith("page:")),
                       "graph_context": context, "graph_context_pages": pages}
        else:
            details["top6"] = [{"id": c["id"], "slug": c["slug"], "breadcrumb": c["breadcrumb"]}
                               for c in gr.get_retriever().search(q["question"], 6)]
        llm.reset_usage()
        t0 = time.perf_counter()
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                result = flat_rag.answer(q["question"]) if name == "flat" else gr.answer(q["question"], hybrid=name == "hybrid")
        except Exception as exc:
            print(f"Failed: {type(exc).__name__}; no provider error payload logged.")
            raise SystemExit(1)
        usage = llm.reset_usage()
        gold = set(q["gold_pages"])
        data["results"][name] = {"output": result, "usage": asdict(usage),
                                 "wall_seconds": round(time.perf_counter()-t0, 3),
                                 "gold_recall": len(set(result["pages"]) & gold)/len(gold), **details}
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        print(name, result.get("subgraph"), "recall=",data["results"][name]["gold_recall"],
              "tokens=", usage.input_tokens, usage.output_tokens, flush=True)
        print(result["answer"], flush=True)
    gr.HUB_DEGREE = default_cutoff


if __name__ == "__main__":
    main()
