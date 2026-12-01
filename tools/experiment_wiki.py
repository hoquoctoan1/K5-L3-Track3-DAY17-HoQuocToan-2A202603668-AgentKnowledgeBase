"""Chạy biên soạn wiki bằng API thật, ghi model/cấu hình và chi phí từng lượt.

Chạy thử: python -m tools.experiment_wiki --limit 10
Chạy đầy đủ: python -m tools.experiment_wiki
"""
import argparse
import contextlib
import io
import json
import os

from kb import compile_wiki as wiki, config


def main():
    """Tách ghi chú chạy thử khỏi bản đầy đủ để thống kê chi phí không bỏ sót bước index."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.limit is not None and args.limit <= 0:
        raise SystemExit("limit phải lớn hơn 0")
    if config.LLM_PROVIDER == "stub":
        raise SystemExit("Cần provider thật")
    label = f"smoke_{args.limit}" if args.limit else "full"
    wiki.NOTES_FILE = config.OUT / f"part4_{label}_notes.json"
    if wiki.NOTES_FILE.exists():
        raise SystemExit(f"Ghi chú đã có: {wiki.NOTES_FILE.name}; tránh ghi đè thống kê của lượt trước.")
    os.environ["LLM_NO_CACHE"] = "1"
    print(f"Starting wiki {label}: {config.MODEL_FAST} / {config.MODEL_STRONG}, fresh API", flush=True)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            stats = wiki.build(args.limit)
    except Exception as exc:
        print(f"Failed: {type(exc).__name__}; no provider error payload logged.", flush=True)
        raise SystemExit(1)
    result = {"provider": config.LLM_PROVIDER, "model_fast": config.MODEL_FAST,
              "model_strong": config.MODEL_STRONG,
              "reasoning_effort": os.getenv("OPENAI_REASONING_EFFORT"),
              "fresh_api": True, "limit": args.limit, "prices": config.PRICE, "stats": stats}
    (config.OUT / f"part4_{label}_run.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
