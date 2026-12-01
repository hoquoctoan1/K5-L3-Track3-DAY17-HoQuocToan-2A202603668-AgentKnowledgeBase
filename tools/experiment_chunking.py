"""So sánh fixed và heading bằng BM25, không gọi LLM hay embedding.

Chạy từ gốc repo: python -m tools.experiment_chunking --limit 10
Trang chuẩn chỉ dùng chấm kết quả sau tìm kiếm, không dùng chọn chunk.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from kb import config
from kb.chunking import build_chunks
from kb.crawl import load_pages
from kb.retriever import Retriever


def run(limit: int = 10, ids: list[str] | None = None, k: int = 6) -> dict:
    """Tìm bằng hai chiến lược trên cùng tập câu hỏi và đo recall trang chuẩn.

    ids chọn câu cụ thể; nếu không có ids thì lấy limit câu đầu. Đầu ra chứa
    cấu hình, tổng hợp và từng kết quả để người học kiểm tra bằng mắt.
    """
    if limit <= 0 or k <= 0:
        raise ValueError("limit và k phải lớn hơn 0")
    questions = json.loads((config.DATA / "questions.json").read_text(encoding="utf-8"))
    if ids is not None:
        unknown = set(ids) - {q["id"] for q in questions}
        if unknown:
            raise ValueError(f"Mã câu hỏi không tồn tại: {sorted(unknown)}")
        questions = [q for q in questions if q["id"] in ids]
    else:
        questions = questions[:limit]
    if not questions:
        raise ValueError("Chưa chọn câu hỏi nào")

    pages = load_pages()
    engines = {}
    counts = {}
    for strategy in ("fixed", "heading"):
        chunks = build_chunks(strategy, pages)
        counts[strategy] = len(chunks)
        # Tắt embedding tường minh: không gọi API dù .env có EMBED_MODEL.
        engines[strategy] = Retriever(chunks, use_embeddings=False)

    rows = []
    for question in questions:
        row = {key: question[key] for key in ("id", "type", "question", "gold_pages")}
        for strategy, engine in engines.items():
            hits = engine.search(question["question"], k)
            # read_page hiện giữ đường dẫn trong slug trên Windows. Chỉ chuẩn hóa
            # bản sao kết quả để so với gold, không sửa dữ liệu hay thuật toán tìm.
            retrieved = {Path(hit["slug"]).name for hit in hits}
            gold = set(question["gold_pages"])
            found = sorted(retrieved & gold)
            row[strategy] = {
                "hits": [
                    {"rank": hit["rank"], "slug": Path(hit["slug"]).name,
                     "breadcrumb": hit["breadcrumb"], "text": hit["text"]}
                    for hit in hits
                ],
                "found_gold": found,
                "missing_gold": sorted(gold - retrieved),
                "recall": len(found) / len(gold) if gold else None,
            }
        rows.append(row)

    summary = {}
    for strategy in engines:
        # Câu không có trang chuẩn không tham gia đo recall hay tỷ lệ đủ nguồn.
        scored = [row[strategy] for row in rows if row["gold_pages"]]
        summary[strategy] = {
            "answerable_questions": len(scored),
            "any_gold": sum(bool(row["found_gold"]) for row in scored),
            "all_gold": sum(not row["missing_gold"] for row in scored),
            "mean_recall": sum(row["recall"] for row in scored) / len(scored) if scored else None,
        }
    return {"settings": {"k": k, "embedding": False, "fixed_size": 1200,
                         "fixed_overlap": 200, "heading_max_chars": 2000},
            "chunk_counts": counts, "summary": summary, "rows": rows}


def markdown(result: dict) -> str:
    """Tạo bảng tổng hợp và danh sách nguồn tìm được/thiếu để kiểm tra thủ công."""
    k = result["settings"]["k"]
    lines = ["# Thí nghiệm Part 2: fixed và heading", "",
             f"BM25, top-{k} chunk, tắt embedding, không gọi LLM. Recall là tỷ lệ trang chuẩn tìm được.", "",
             "| Cách chia | Số chunk | Có ít nhất một nguồn | Đủ nguồn | Recall trung bình |",
             "|---|---:|---:|---:|---:|"]
    for strategy, stats in result["summary"].items():
        n = stats["answerable_questions"]
        recall = stats["mean_recall"]
        formatted = f"{recall:.1%}" if recall is not None else "Không áp dụng"
        lines.append(f"| {strategy} | {result['chunk_counts'][strategy]} | {stats['any_gold']}/{n} | {stats['all_gold']}/{n} | {formatted} |")
    lines += ["", "| Câu | Loại | Fixed: số nguồn đúng | Heading: số nguồn đúng |",
              "|---|---|---:|---:|"]
    for row in result["rows"]:
        gold_count = len(set(row["gold_pages"]))
        values = [f"{len(row[s]['found_gold'])}/{gold_count}" if gold_count else "Không áp dụng"
                  for s in ("fixed", "heading")]
        lines.append(f"| {row['id']} | {row['type']} | {values[0]} | {values[1]} |")
    for row in result["rows"]:
        lines += ["", f"## {row['id']}: {row['question']}", "",
                  "Trang chuẩn: " + (", ".join(row["gold_pages"]) or "Không có"), ""]
        for strategy in ("fixed", "heading"):
            lines.append(f"**{strategy}**")
            lines.append("")
            for hit in row[strategy]["hits"]:
                lines.append(f"- {hit['rank']}. `{hit['slug']}` — {hit['breadcrumb']}")
            lines += ["", "Nguồn còn thiếu: " + (", ".join(row[strategy]["missing_gold"]) or "Không có"), ""]
    lines += ["Recall trang không chứng minh chunk chứa đủ bằng chứng hay câu trả lời đúng.",
              "Hai cấu hình có kích thước khác nhau; kết quả chưa tách riêng tác động của cách chia và kích thước."]
    return "\n".join(lines) + "\n"


def main() -> None:
    """Đọc tham số, chạy thí nghiệm và lưu cả số liệu JSON lẫn bảng Markdown."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--ids", help="Các mã câu hỏi cách nhau bằng dấu phẩy; ưu tiên hơn --limit")
    parser.add_argument("--k", type=int, default=6)
    args = parser.parse_args()
    ids = [value.strip() for value in args.ids.split(",") if value.strip()] if args.ids else None
    result = run(args.limit, ids, args.k)
    output = config.OUT / "part2_experiment"
    output.with_suffix(".json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    report = markdown(result)
    output.with_suffix(".md").write_text(report, encoding="utf-8")
    print(report.split("\n## ", 1)[0])
    print(f"Chi tiết: {output.with_suffix('.md')}")
    print(f"Nội dung chunk và số liệu: {output.with_suffix('.json')}")


if __name__ == "__main__":
    main()
