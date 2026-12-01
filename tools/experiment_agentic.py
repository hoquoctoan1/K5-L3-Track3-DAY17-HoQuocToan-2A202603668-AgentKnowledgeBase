"""Chạy flat/agentic trên cùng câu hỏi và lưu trace thật cho Part 3.

Ví dụ: python -m tools.experiment_agentic --ids q01,q09,q24
Không đưa đáp án chuẩn hay gold_pages vào hàm trả lời.
"""
import argparse
import contextlib
from dataclasses import asdict
import io
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

from kb import agentic_rag, config, flat_rag, llm


def main():
    """Đọc câu hỏi đã chọn, chạy hai hệ thống và lưu từng kết quả ngay sau khi xong."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ids", default="q01,q09,q24")
    parser.add_argument("--fresh", action="store_true", help="Gọi API mới, không đọc cache hay bỏ qua kết quả cũ")
    parser.add_argument("--output", default="part3_experiment", help="Tên file đầu ra trong out, không gồm đuôi")
    parser.add_argument("--link-first", action="store_true", help="Biến thể kiểm soát: một chunk ban đầu, ưu tiên follow_links khi thiếu")
    args = parser.parse_args()
    ids = set(args.ids.split(","))
    questions = json.loads((config.DATA / "questions.json").read_text(encoding="utf-8"))
    unknown = ids - {q["id"] for q in questions}
    if unknown:
        raise SystemExit(f"Unknown ids: {sorted(unknown)}")
    if config.LLM_PROVIDER == "stub":
        raise SystemExit("Cần provider thật để đo Part 3.")
    config.EMBED_MODEL = ""  # Chỉ BM25, không phát sinh API embedding.
    if args.link_first:
        # Chỉ đổi chính sách trong tiến trình thí nghiệm; không đổi code agent mặc định.
        search = agentic_rag.tool_search
        agentic_rag.tool_search = lambda query: search(query, k=1)
        agentic_rag.JUDGE_SYSTEM += (
            "\nControlled link-first experiment: the initial search contains one chunk. "
            "For this experiment search is unavailable after the initial retrieval. "
            "If evidence is insufficient and no follow_links action has been taken, "
            "you MUST choose follow_links for a known page relevant to the missing facts. "
            "After listing links, use open_page on a relevant linked page to read its content. "
            "Do not treat a list of links as factual evidence answering the question."
        )
    if Path(args.output).name != args.output:
        raise SystemExit("--output phải là tên file, không phải đường dẫn")
    if args.fresh:
        os.environ["LLM_NO_CACHE"] = "1"
    path = config.OUT / (args.output + ".json")
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() and not args.fresh else {}
    data["fresh_api"] = args.fresh
    data["link_first_controlled"] = args.link_first
    data["initial_agentic_k"] = 1 if args.link_first else 4
    data["started_utc"] = datetime.now(timezone.utc).isoformat()
    data["models"] = {"provider": config.LLM_PROVIDER, "strong": config.MODEL_STRONG, "fast": config.MODEL_FAST}
    results = data.setdefault("results", {})
    for q in questions:
        if q["id"] not in ids:
            continue
        row = results.setdefault(q["id"], {"question": q["question"], "type": q["type"]})
        for name, fn in (("flat", flat_rag.answer), ("agentic", agentic_rag.answer)):
            if name in row:
                continue
            print(f"Running {q['id']} {name} ...", flush=True)
            llm.reset_usage()
            start = time.perf_counter()
            try:
                # Không phát tán thông báo lỗi provider có thể chứa dữ liệu nhạy cảm.
                with contextlib.redirect_stdout(io.StringIO()):
                    out = fn(q["question"])
            except Exception as exc:
                print(f"Stopped: {type(exc).__name__}; no error payload logged.", flush=True)
                raise SystemExit(1)
            usage = llm.reset_usage()
            row[name] = {"output": out, "usage": asdict(usage), "wall_seconds": round(time.perf_counter()-start, 3)}
            path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"Saved {q['id']} {name}: {usage.calls} calls, {usage.input_tokens}/{usage.output_tokens} tokens", flush=True)
            if name == "agentic":
                print(json.dumps(out["trace"], ensure_ascii=False), flush=True)
    print(f"Saved: {path}", flush=True)


if __name__ == "__main__":
    main()
