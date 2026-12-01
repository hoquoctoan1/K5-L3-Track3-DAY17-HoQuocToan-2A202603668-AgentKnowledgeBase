"""Lớp gọi LLM dùng chung cho các hệ thống trong lab.
Chọn provider qua LLM_PROVIDER; chọn model qua tầng strong hoặc fast.
Hỗ trợ Anthropic, Bedrock, OpenAI, các CLI cục bộ và stub giả cho test offline.
chat quản lý cache theo nội dung, thử lại khi lỗi và thống kê token/thời gian.
imap/pmap chạy song song và gộp usage từ luồng con. Cache giúp tránh gọi API lặp lại.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import threading
import time
import urllib.request
from dataclasses import dataclass, field
from typing import Callable, Iterator

from . import config

_CACHE_FILE = config.CACHE_DIR / "llm_cache.jsonl"
_lock = threading.Lock()
_cache: dict[str, dict] | None = None


@dataclass
class Usage:
    """Bộ đếm lời gọi, token, cache hit và thời gian LLM; tách token theo strong/fast.
    seconds là thời gian trong các lời gọi LLM, không phải luôn là thời gian đồng hồ toàn chương trình.
    Cache hit vẫn cộng token và thời gian gốc để các lần benchmark có thể so sánh.
    Chi phí tính từ các bộ đếm này là chi phí ước lượng, không phải hóa đơn API của lần chạy lại.
    """
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cached_calls: int = 0
    seconds: float = 0.0
    by_tier: dict = field(default_factory=lambda: {"strong": [0, 0], "fast": [0, 0]})

    def cost_usd(self) -> float:
        """Ước lượng USD từ token vào/ra của từng tầng model và bảng config.PRICE.
        Giá được tính theo một triệu token; cộng chi phí strong và fast rồi trả về số thực.
        """
        total = 0.0
        for tier, (tin, tout) in self.by_tier.items():
            pin, pout = config.PRICE[tier]
            total += tin / 1e6 * pin + tout / 1e6 * pout
        return total


_local = threading.local()


def usage() -> Usage:
    """Lấy bộ đếm Usage riêng của luồng hiện tại; tạo mới nếu chưa có.
    threading.local giúp các công việc song song không ghi chung một bộ đếm.
    """
    if not hasattr(_local, "usage"):
        _local.usage = Usage()
    return _local.usage


def reset_usage() -> Usage:
    """Trả về bộ đếm hiện tại và thay bằng bộ đếm mới cho luồng đang chạy.
    Dùng để tách chi phí trả lời khỏi chi phí judge hoặc đo một giai đoạn riêng.
    """
    old = usage()
    _local.usage = Usage()
    return old


def _merge(into: Usage, other: Usage) -> None:
    """Cộng các chỉ số của other vào into, gồm token từng tầng model.
    Sửa trực tiếp into; hàm không tự khóa, nơi gọi cần đồng bộ khi chạy song song.
    """
    into.calls += other.calls
    into.cached_calls += other.cached_calls
    into.input_tokens += other.input_tokens
    into.output_tokens += other.output_tokens
    into.seconds += other.seconds
    for tier, (tin, tout) in other.by_tier.items():
        into.by_tier[tier][0] += tin
        into.by_tier[tier][1] += tout


def imap(fn: Callable, items: list, workers: int | None = None) -> Iterator:
    """Chạy fn trên items bằng nhiều luồng, thích hợp khi phần lớn thời gian chờ API.
    Trả kết quả lần lượt theo thứ tự đầu vào; phần tử sau có thể phải chờ phần tử trước.
    Usage của các luồng con được cộng vào bộ đếm của luồng gọi.
    workers=None thì dùng config.WORKERS; lỗi trong công việc được truyền ra nơi lấy kết quả.
    """
    from concurrent.futures import ThreadPoolExecutor

    parent = usage()

    def run(item):
        """Chạy fn cho một phần tử trong luồng con với bộ đếm usage riêng.
        Khối finally luôn gộp thống kê vào luồng gọi dưới khóa, kể cả khi fn phát sinh lỗi.
        """
        reset_usage()
        try:
            return fn(item)
        finally:
            child = reset_usage()
            with _lock:
                _merge(parent, child)

    with ThreadPoolExecutor(max_workers=workers or config.WORKERS) as pool:
        yield from pool.map(run, items)


def pmap(fn: Callable, items: list, workers: int | None = None) -> list:
    """Giống imap nhưng thu toàn bộ kết quả thành list trước khi trả về.
    Giữ thứ tự đầu vào và gộp usage của các luồng con vào luồng gọi.
    """
    return list(imap(fn, items, workers))


def approx_tokens(text: str) -> int:
    """Ước lượng token bằng số ký tự chia 4, tối thiểu 1.
    Phù hợp so sánh tương đối với văn bản tiếng Anh; không phải tokenizer chính xác của model.
    """
    return max(1, len(text) // 4)


# --- Bộ nhớ đệm phản hồi
def _load_cache() -> dict[str, dict]:
    """Đọc file cache JSONL vào dict trong bộ nhớ ở lần gọi đầu tiên.
    Bỏ qua dòng JSON hỏng hoặc thiếu key; những lần sau tái dùng dict đã nạp.
    """
    global _cache
    if _cache is None:
        _cache = {}
        if _CACHE_FILE.exists():
            for line in _CACHE_FILE.read_text().splitlines():
                try:
                    row = json.loads(line)
                    _cache[row["key"]] = row
                except (json.JSONDecodeError, KeyError):
                    continue
    return _cache


def _cache_key(model: str, system: str, prompt: str, max_tokens: int) -> str:
    """Băm model, system, prompt và max_tokens thành khóa cache MD5.
    Các đầu vào này phải giống nhau mới dùng lại cùng phản hồi; nơi gọi gắn provider vào model.
    """
    raw = json.dumps([model, system, prompt, max_tokens], ensure_ascii=False)
    return hashlib.md5(raw.encode()).hexdigest()


# --- Các cách gọi nhà cung cấp model
THINKING_FLOOR = int(os.getenv("LLM_MIN_MAX_TOKENS", "2048"))


def _anthropic(model: str, system: str, prompt: str, max_tokens: int) -> tuple[str, int, int]:
    """Gửi yêu cầu HTTP tới Anthropic Messages API bằng key từ biến môi trường.
    Áp dụng ngưỡng THINKING_FLOOR cho giới hạn token yêu cầu, lấy các khối text.
    Trả về (văn bản, token đầu vào, token đầu ra) theo thống kê provider.
    """
    base = os.getenv("ANTHROPIC_BASE_URL", "https://api.anthropic.com").rstrip("/")
    # Không truyền temperature/top_p; theo cấu hình provider này, tham số tùy chỉnh có thể bị từ chối.
    # Đầu ra các lần gọi mới có thể khác nhau; cache giữ phản hồi dùng lại ổn định.
    # Token suy luận có thể nằm trong giới hạn đầu ra, nên max_tokens quá nhỏ
    # có thể cắt mất câu trả lời. Chỉ tăng giới hạn khi gửi request;
    # khóa cache vẫn dùng max_tokens ban đầu từ nơi gọi.
    body = {"model": model, "max_tokens": max(max_tokens, THINKING_FLOOR),
            "system": system, "messages": [{"role": "user", "content": prompt}]}
    req = urllib.request.Request(
        base + "/v1/messages", data=json.dumps(body).encode(), method="POST",
        headers={"x-api-key": os.environ["ANTHROPIC_API_KEY"], "anthropic-version": "2023-06-01",
                 "content-type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read())
    text = "".join(b.get("text", "") for b in data["content"] if b.get("type") == "text")
    return text, data["usage"]["input_tokens"], data["usage"]["output_tokens"]


def _bedrock(model: str, system: str, prompt: str, max_tokens: int) -> tuple[str, int, int]:
    """Gọi Bedrock Converse qua boto3 với model, system và prompt.
    Lấy vùng AWS từ môi trường, áp dụng THINKING_FLOOR cho token đầu ra.
    Trả về (văn bản, token đầu vào, token đầu ra); cần cấu hình AWS phù hợp.
    """
    import boto3  # Thư viện tùy chọn, chỉ cần cho Bedrock

    # Lưu ý khả năng tương thích: một số model Bedrock dùng endpoint Messages/Mantle;
    # đoạn code này dùng Converse, không truyền temperature như _anthropic.
    client = boto3.client("bedrock-runtime", region_name=os.getenv("AWS_REGION", "us-east-1"))
    resp = client.converse(
        modelId=model, system=[{"text": system}],
        messages=[{"role": "user", "content": [{"text": prompt}]}],
        inferenceConfig={"maxTokens": max(max_tokens, THINKING_FLOOR)})
    text = "".join(c.get("text", "") for c in resp["output"]["message"]["content"])
    return text, resp["usage"]["inputTokens"], resp["usage"]["outputTokens"]


def _openai(model: str, system: str, prompt: str, max_tokens: int) -> tuple[str, int, int]:
    """Gọi Chat Completions qua SDK OpenAI; OPENAI_BASE_URL có thể đổi endpoint.
    SDK đọc OPENAI_API_KEY từ môi trường. Gửi system và prompt, giới hạn bằng max_completion_tokens.
    Trả về nội dung lựa chọn đầu tiên cùng token vào/ra do API báo.
    """
    from openai import OpenAI

    client = OpenAI(base_url=os.getenv("OPENAI_BASE_URL") or None)
    # Cho phép tắt suy luận khi ưu tiên tiết kiệm token với model hỗ trợ.
    extra = {}
    if os.getenv("OPENAI_REASONING_EFFORT"):
        extra["reasoning_effort"] = os.environ["OPENAI_REASONING_EFFORT"]
    resp = client.chat.completions.create(
        # Dùng max_completion_tokens cho giới hạn đầu ra, không đặt temperature tùy chỉnh.
        model=model, max_completion_tokens=max_tokens,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": prompt}], **extra)
    u = resp.usage
    return resp.choices[0].message.content or "", u.prompt_tokens, u.completion_tokens


def _claude_cli(model: str, system: str, prompt: str, max_tokens: int) -> tuple[str, int, int]:
    # Lệnh CLI này không truyền temperature/max_tokens; số token chỉ là ước lượng.
    # --system-prompt thay chỉ dẫn mặc định của agent lập trình; nếu thiếu, model có thể
    # tìm trong thư mục lab thay vì trả lời ở chế độ closed_book không có tài liệu.
    # Chạy trong thư mục tạm để tách phiên CLI khỏi file và hướng dẫn của lab.
    """Gọi chương trình claude trong thư mục tạm, tắt công cụ và đặt system prompt.
    Tránh để model đọc corpus khi đánh giá closed_book. CLI lỗi thì ném RuntimeError.
    Trả về văn bản và token ước lượng; tham số max_tokens không được truyền cho CLI.
    """
    import tempfile

    out = subprocess.run(
        ["claude", "-p", "--model", model, "--output-format", "text", "--tools", "",
         "--system-prompt", system],
        input=prompt, capture_output=True, text=True, timeout=300, cwd=tempfile.gettempdir())
    if out.returncode != 0:
        raise RuntimeError(f"claude -p failed (exit {out.returncode}): {(out.stderr or out.stdout).strip()[-400:]}")
    text = out.stdout.strip()
    return text, approx_tokens(system + prompt), approx_tokens(text)


def _codex_cli(model: str, system: str, prompt: str, max_tokens: int) -> tuple[str, int, int]:
    """Gọi codex exec trong thư mục tạm, yêu cầu trả lời không dùng công cụ.
    Gộp system/prompt thành đầu vào, đọc câu trả lời cuối từ file tạm.
    CLI lỗi thì ném RuntimeError; trả về văn bản và token ước lượng. max_tokens không được áp dụng.
    """
    import tempfile

    full = f"Follow these instructions exactly and do not use any tools.\n<system>\n{system}\n</system>\n\n{prompt}"
    with tempfile.NamedTemporaryFile("r", suffix=".txt") as last:
        out = subprocess.run(
            ["codex", "exec", "--skip-git-repo-check", "-s", "read-only", "-m", model,
             "-c", "model_reasoning_effort=low", "-o", last.name, "-"],
            input=full, capture_output=True, text=True, timeout=600, cwd=tempfile.gettempdir())
        if out.returncode != 0:
            raise RuntimeError(f"codex exec failed (exit {out.returncode}): {(out.stderr or out.stdout).strip()[-400:]}")
        text = open(last.name).read().strip()
    return text, approx_tokens(full), approx_tokens(text)


# Test thay STUB bằng hàm (system, prompt) -> chuỗi để không gọi mạng.
STUB: Callable[[str, str], str] = lambda system, prompt: "STUB"


def _stub(model: str, system: str, prompt: str, max_tokens: int) -> tuple[str, int, int]:
    """Gọi hàm STUB giả do test có thể thay thế, không truy cập mạng.
    Trả về văn bản cùng token ước lượng để test dùng cùng giao diện như provider thật.
    """
    text = STUB(system, prompt)
    return text, approx_tokens(system + prompt), approx_tokens(text)


_PROVIDERS = {"anthropic": _anthropic, "bedrock": _bedrock, "openai": _openai,
              "claude-cli": _claude_cli, "codex-cli": _codex_cli, "stub": _stub}


# --- Giao diện gọi dùng chung
def chat(prompt: str, system: str = "You are a helpful assistant.", tier: str = "strong",
         max_tokens: int = 1024, use_cache: bool = True) -> str:
    """Cổng gọi LLM dùng chung: chọn provider và model strong/fast theo cấu hình.
    Tạo khóa và ưu tiên cache nếu bật (trừ stub); cache hit vẫn cộng thống kê gốc.
    Nếu cần gọi provider thì thử tối đa 4 lần, chờ tăng dần giữa các lần lỗi.
    Cộng usage, lưu phản hồi thành một dòng JSONL dưới khóa đồng bộ rồi trả về văn bản.
    use_cache=False hoặc LLM_NO_CACHE=1 bỏ đọc cache; phản hồi mới vẫn được ghi cache.
    """
    provider = os.getenv("LLM_PROVIDER", config.LLM_PROVIDER).lower()
    model = config.MODEL_STRONG if tier == "strong" else config.MODEL_FAST
    key = _cache_key(f"{provider}:{model}", system, prompt, max_tokens)
    cache = _load_cache()
    use_cache = use_cache and os.getenv("LLM_NO_CACHE", "") != "1"
    u = usage()
    if use_cache and provider != "stub" and key in cache:
        row = cache[key]
        u.calls += 1
        u.cached_calls += 1
        u.input_tokens += row["in"]
        u.output_tokens += row["out"]
        u.by_tier[tier][0] += row["in"]
        u.by_tier[tier][1] += row["out"]
        u.seconds += row.get("sec", 0.0)   # Cộng thời gian gốc để kết quả từ cache vẫn so sánh được
        return row["text"]

    fn = _PROVIDERS[provider]
    t0 = time.time()
    for attempt in range(4):
        try:
            text, tin, tout = fn(model, system, prompt, max_tokens)
            break
        except Exception as exc:  # Thử lại khi lỗi, tăng dần thời gian chờ
            if attempt == 3 or provider == "stub":
                raise
            wait = 2 ** attempt * 3
            print(f"  [llm] {type(exc).__name__}: {str(exc)[:120]} -> retry in {wait}s")
            time.sleep(wait)
    sec = time.time() - t0
    u.seconds += sec
    u.calls += 1
    u.input_tokens += tin
    u.output_tokens += tout
    u.by_tier[tier][0] += tin
    u.by_tier[tier][1] += tout
    if provider != "stub":
        row = {"key": key, "text": text, "in": tin, "out": tout, "sec": round(sec, 2)}
        with _lock:
            cache[key] = row
            with _CACHE_FILE.open("a") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return text


def parse_json(text: str, default=None):
    """Cố lấy đối tượng hoặc mảng JSON đầu tiên trong câu trả lời có thể kèm lời dẫn/khối code.
    Bỏ dấu ```; cắt từ dấu mở đầu tiên tới dấu đóng cuối tương ứng rồi dùng json.loads.
    Nếu không tìm thấy hoặc đọc lỗi thì trả về default. Đây là cách tách đơn giản, không phải bộ sửa JSON.
    """
    text = re.sub(r"```(?:json)?", "", text)
    starts = [i for i in (text.find("["), text.find("{")) if i != -1]
    if not starts:
        return default
    start = min(starts)
    closer = "]" if text[start] == "[" else "}"
    end = text.rfind(closer)
    if end > start:
        try:
            return json.loads(text[start:end + 1])
        except json.JSONDecodeError:
            pass
    return default
