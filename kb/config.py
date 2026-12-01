"""Cấu hình dùng chung: đường dẫn dữ liệu, provider/model và giá token.
Tự đọc .env ở gốc repo; biến môi trường có sẵn được ưu tiên hơn giá trị trong file.
Khi import module sẽ tạo các thư mục đầu ra nếu chưa có. Chỉ giữ key trong .env."""
from __future__ import annotations

import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RAW_DIR = DATA / "raw"            # Part 1: mỗi trang tài liệu được lưu thành một file Markdown
WIKI_DIR = DATA / "wiki"          # Part 4: các bài wiki đã biên soạn theo chủ đề
OUT = ROOT / "out"                # Đồ thị, kết quả benchmark và dữ liệu cache
CACHE_DIR = OUT / "cache"

SITE_ROOT = "https://dark-kazansky.github.io/graph-nexus-docs/"
SITE_START = SITE_ROOT + "site/index.html"


def _load_dotenv() -> None:
    """Đọc cấu hình .env ở gốc repo vào biến môi trường.
    Bỏ dòng rỗng/comment; tách KEY=VALUE, xử lý giá trị có dấu nháy và comment cuối dòng.
    Dùng setdefault: biến đã tồn tại trong terminal có ưu tiên cao hơn .env.
    Không có file thì giữ cấu hình môi trường/default; không in key ra màn hình."""
    env = ROOT / ".env"
    if not env.exists():
        return
    for line in env.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, raw = line.partition("=")
        value = raw.lstrip()
        if value[:1] in ("'", '"') and value[0] in value[1:]:
            value = value[1:value.index(value[0], 1)]          # Có dấu nháy: giữ nguyên nội dung bên trong, kể cả dấu #
        elif value.startswith("#") and raw[:1].isspace():
            value = ""                                         # Giá trị bắt đầu bằng comment có khoảng trắng thì rỗng; KEY=#x vẫn giữ #x
        else:
            value = re.split(r"\s#", value, maxsplit=1)[0].strip()   # Không có dấu nháy: bỏ comment có khoảng trắng trước #, nhưng giữ x#y
        os.environ.setdefault(key.strip(), value)


_load_dotenv()

# Chọn provider qua LLM_PROVIDER; openai có thể dùng endpoint tương thích OpenAI.
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "anthropic").lower()
MODEL_STRONG = os.getenv("MODEL_STRONG", "claude-sonnet-5-5")   # Model mạnh: trả lời, trích thông tin, biên soạn wiki
MODEL_FAST = os.getenv("MODEL_FAST", "claude-haiku-5-5")        # Model nhanh: đánh giá ngữ cảnh và gắn chủ đề; xem từng nơi gọi llm.chat
# Embedding tùy chọn qua API tương thích OpenAI; để trống thì chỉ dùng BM25.
EMBED_MODEL = os.getenv("EMBED_MODEL", "")

# Số luồng gọi LLM khi index/benchmark; giảm nếu gặp giới hạn tốc độ API.
WORKERS = int(os.getenv("WORKERS", "4"))

# Giá USD/triệu token (vào, ra), chỉ dùng ước lượng chi phí trong báo cáo.
# Cần đặt giá đúng của provider/model trong .env để số liệu chi phí có ý nghĩa.
PRICE = {
    "strong": (float(os.getenv("PRICE_STRONG_IN", "2")), float(os.getenv("PRICE_STRONG_OUT", "10"))),
    "fast": (float(os.getenv("PRICE_FAST_IN", "0.10")), float(os.getenv("PRICE_FAST_OUT", "0.50"))),
}

for _d in (RAW_DIR, WIKI_DIR, OUT, CACHE_DIR):
    _d.mkdir(parents=True, exist_ok=True)
