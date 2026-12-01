"""Part 1 — Tải HTML của site và lưu tài liệu Markdown có metadata (code cho sẵn).
Corpus đã có trong data/raw nên thông thường chỉ cần load_pages, không phải crawl lại.
Mỗi trang có url, title, section, prev/next, links, symbols, markdown và slug khi đọc file.
links hỗ trợ agent/graph; symbols là tên API lấy từ anchor để tạo cạnh không cần LLM.
Chạy thử crawl: python -m kb.crawl --max-pages 10 (có tải mạng và ghi file corpus)."""
from __future__ import annotations

import argparse
import re
import time
import urllib.request
from html import unescape
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urljoin, urlparse

from . import config

USER_AGENT = "AICB-Lab17-crawler/1.0 (course exercise; polite, low rate)"


def slug_for(url: str) -> str:
    """Đổi URL thành mã trang (slug) dùng làm tên file/id.
    Bỏ tiền tố đường dẫn của site, đuôi .html hoặc /index.html; chuyển chữ thường,
    thay nhóm ký tự đặc biệt bằng dấu -. Nếu kết quả rỗng thì dùng index."""
    path = urlparse(url).path.replace("/graph-nexus-docs/", "", 1)
    path = re.sub(r"(/index)?\.html$", "", path).strip("/")
    return re.sub(r"[^a-z0-9]+", "-", path.lower()).strip("-") or "index"


def anchor_to_symbol(anchor: str) -> str:
    """Đổi anchor API thành tên có dấu chấm: Chart_expand_options -> Chart.expand.options."""
    return anchor.replace("_", ".")


class _MarkdownExtractor(HTMLParser):
    """Bộ đọc HTML dùng trạng thái để chuyển phần main sang Markdown.
    Giữ heading, đoạn văn, danh sách, bảng và code; thu liên kết cùng prev/next.
    Bỏ nội dung script/style/nav và không xuất hình ảnh."""

    BLOCK = {"p", "div", "section", "ul", "ol", "table", "tr", "br", "figure", "dl", "dt", "dd"}

    def __init__(self, page_url: str):
        """Khởi tạo trạng thái phân tích cho page_url.
        out chứa mảnh Markdown; in_main/in_pre đánh dấu vùng đang đọc; skip là độ sâu vùng bỏ qua.
        links giữ URL tuyệt đối; prev và next giữ liên kết chuyển trang."""
        super().__init__(convert_charrefs=True)
        self.page_url = page_url
        self.out: list[str] = []
        self.in_main = False
        self.in_pre = False
        self.skip = 0                # Độ sâu các vùng điều hướng/script/style cần bỏ qua
        self.links: list[str] = []   # Các URL tuyệt đối thu được trong phần main
        self.prev = self.next = ""

    # --- Hàm hỗ trợ
    def _emit(self, text: str) -> None:
        """Thêm text vào bộ đệm chỉ khi đang ở main và không trong vùng bị bỏ qua."""
        if self.in_main and not self.skip:
            self.out.append(text)

    def handle_starttag(self, tag, attrs):
        """HTMLParser gọi khi gặp thẻ mở.
        Cập nhật trạng thái main/code/vùng bỏ qua, thu URL liên kết, rồi thêm dấu Markdown
        tương ứng cho heading, danh sách, ô bảng, code hoặc ngắt dòng."""
        a = dict(attrs)
        if tag == "main":
            self.in_main = True
        if not self.in_main:
            return
        cls = a.get("class", "") or ""
        if tag in ("script", "style", "nav"):
            self.skip += 1
        if tag == "a" and a.get("href"):
            href = urljoin(self.page_url, a["href"])
            if "prev" in cls.split():
                self.prev = href
            elif "next" in cls.split():
                self.next = href
            else:
                self.links.append(href)
        if self.skip:
            return
        if re.fullmatch(r"h[1-6]", tag):
            self._emit("\n\n" + "#" * int(tag[1]) + " ")
        elif tag == "pre":
            self.in_pre = True
            self._emit("\n\n```\n")
        elif tag == "li":
            self._emit("\n- ")
        elif tag in ("td", "th"):
            self._emit(" | ")
        elif tag == "code" and not self.in_pre:
            self._emit("`")
        elif tag in self.BLOCK:
            self._emit("\n\n" if tag in ("p", "table", "ul", "ol") else "\n")

    def handle_endtag(self, tag):
        """HTMLParser gọi khi gặp thẻ đóng.
        Thoát vùng main hoặc vùng bỏ qua; đóng khối code/code nội dòng và kết thúc heading."""
        if not self.in_main:
            return
        if tag in ("script", "style", "nav"):
            self.skip -= 1
            return
        if tag == "main":
            self.in_main = False
            return
        if self.skip:
            return
        if tag == "pre":
            self.in_pre = False
            self._emit("\n```\n")
        elif tag == "code" and not self.in_pre:
            self._emit("`")
        elif re.fullmatch(r"h[1-6]", tag):
            self._emit("\n")

    def handle_data(self, data):
        """Xử lý nội dung chữ trong HTML: bỏ phần ngoài main hoặc đang skip.
        Trong khối code giữ nguyên khoảng trắng; ngoài code gộp các khoảng trắng thành một dấu cách."""
        if not self.in_main or self.skip:
            return
        if self.in_pre:
            self._emit(data)
        else:
            self._emit(re.sub(r"\s+", " ", data))

    def markdown(self) -> str:
        """Ghép bộ đệm, xóa khoảng trắng cuối dòng và thu gọn nhiều dòng trống.
        Giải mã thực thể HTML rồi trả về Markdown kết thúc bằng một ký tự xuống dòng."""
        text = "".join(self.out)
        text = re.sub(r"[ \t]+\n", "\n", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        return unescape(text).strip() + "\n"


def html_to_page(url: str, html: str) -> dict:
    """Chuyển HTML của một URL thành dict chứa nội dung và metadata.
    Bỏ anchor heading, lấy title/section, thu prev/next, links nội bộ và symbols từ anchor API.
    markdown dùng cho retrieval; all_links phục vụ hàng đợi crawl và không ghi vào header."""
    # Bỏ liên kết dấu # của heading trước khi phân tích để không lẫn vào nội dung.
    html = re.sub(r'<a class="heading-anchor"[^>]*>.*?</a>', "", html, flags=re.S)
    parser = _MarkdownExtractor(url)
    parser.feed(html)
    title_m = re.search(r"<h1[^>]*>(.*?)</h1>", html, re.S) or re.search(r"<title>(.*?)</title>", html, re.S)
    title = unescape(re.sub(r"<[^>]+>", "", title_m.group(1))).split(" — ")[0].strip() if title_m else slug_for(url)

    rel = urlparse(url).path.replace("/graph-nexus-docs/", "", 1).split("/")
    section = rel[1] if rel[0] == "graph-nexus" and len(rel) > 2 else rel[0]
    if section == "timeline" and len(rel) > 3:
        section = f"timeline-{rel[2]}"          # Phân biệt section timeline-js và timeline-react

    doc_links, symbols = [], []
    for href in parser.links:
        if not href.startswith(config.SITE_ROOT):
            continue
        base, _, frag = href.partition("#")
        if base.endswith("/api.html") and frag and "timeline" not in base:
            symbols.append(anchor_to_symbol(frag))
        if base.endswith(".html") and base.split("#")[0] != url:
            doc_links.append(slug_for(base))
    return {
        "url": url, "title": title, "section": section,
        "prev": slug_for(parser.prev) if parser.prev else "",
        "next": slug_for(parser.next) if parser.next else "",
        "links": sorted(set(doc_links)), "symbols": sorted(set(symbols)),
        "markdown": parser.markdown(), "all_links": parser.links + [parser.prev, parser.next],
    }


def render(page: dict) -> str:
    """Chuyển dict trang thành chuỗi Markdown có header metadata giữa hai dòng ---.
    Các trường links/symbols được nối bằng dấu phẩy; phần thân giữ page[markdown]."""
    head = ["---"] + [f"{k}: {page[k] if isinstance(page[k], str) else ', '.join(page[k])}"
                      for k in ("url", "title", "section", "prev", "next", "links", "symbols")] + ["---"]
    return "\n".join(head) + "\n" + page["markdown"]


def read_page(path) -> dict:
    """Đọc file data/raw/*.md UTF-8 và tách header khỏi phần thân.
    Trả về dict metadata; links/symbols thành list, markdown là phần thân, slug lấy từ tên đường dẫn."""
    text = open(path, encoding="utf-8").read()
    _, header, body = text.split("---\n", 2)
    meta = {}
    for line in header.strip().splitlines():
        key, _, value = line.partition(": ")
        meta[key.strip()] = value.strip()
    for key in ("links", "symbols"):
        meta[key] = [v for v in meta.get(key, "").split(", ") if v]
    meta["slug"] = Path(path).stem
    meta["markdown"] = body
    return meta


def load_pages() -> list[dict]:
    """Đọc toàn bộ file .md trong data/raw theo thứ tự tên file.
    Trả về danh sách dict trang; đây là đầu vào dùng chung cho các phần của lab."""
    return [read_page(p) for p in sorted(config.RAW_DIR.glob("*.md"))]


def crawl(start: str, max_pages: int, delay: float) -> int:
    """Thu thập trang theo hàng đợi liên kết, tối đa max_pages trang hợp lệ.
    Chỉ tải URL .html trong SITE_ROOT, bỏ URL đã thăm và trang quá ngắn; lỗi tải thì bỏ qua.
    Ghi từng trang thành data/raw/<slug>.md, thêm liên kết mới, nghỉ delay giây giữa các trang lưu.
    Trả về số trang đã lưu; có dùng mạng và ghi đè file cùng slug."""
    seen, queue, saved = set(), [start], 0
    while queue and saved < max_pages:
        url = queue.pop(0).split("#")[0]
        if url in seen or not url.startswith(config.SITE_ROOT) or not url.endswith(".html"):
            continue
        seen.add(url)
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            html = urllib.request.urlopen(req, timeout=30).read().decode("utf-8", "replace")
        except Exception as exc:
            print(f"  ! {url}: {exc}")
            continue
        page = html_to_page(url, html)
        if len(page["markdown"]) < 50:
            print(f"  - skip (empty): {url}")
            continue
        (config.RAW_DIR / f"{slug_for(url)}.md").write_text(render(page), encoding="utf-8")
        saved += 1
        print(f"  [{saved:3d}] {slug_for(url)}  ({len(page['markdown'])} chars, {len(page['symbols'])} symbols)")
        queue.extend(h for h in page["all_links"] if h)
        time.sleep(delay)
    return saved


def main() -> None:
    """Đọc các tùy chọn --start, --max-pages, --delay từ dòng lệnh.
    Gọi crawl và in số trang cùng thư mục đã lưu."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", default=config.SITE_START)
    ap.add_argument("--max-pages", type=int, default=200)
    ap.add_argument("--delay", type=float, default=0.3, help="seconds between requests (be polite)")
    args = ap.parse_args()
    n = crawl(args.start, args.max_pages, args.delay)
    print(f"Saved {n} pages to {config.RAW_DIR}")


if __name__ == "__main__":
    main()
