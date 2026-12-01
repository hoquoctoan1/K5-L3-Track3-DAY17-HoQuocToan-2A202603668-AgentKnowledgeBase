"""Part 2a — Chia tài liệu thành các đoạn nhỏ (chunk) để tìm kiếm.
fixed: cửa sổ ký tự có chồng lặp. heading: chia theo tiêu đề, giữ nguyên khối code.
Mỗi chunk có id, slug, title, section, breadcrumb và text. Breadcrumb là đường dẫn
như Tên trang > H2 > H3, giúp đoạn tách riêng vẫn có ngữ cảnh."""
from __future__ import annotations

import re

from .crawl import load_pages

_HEADING = re.compile(r"^(#{1,6})\s+(.*)$")
_FENCE = re.compile(r"^```")


def fixed_chunks(page: dict, size: int = 1200, overlap: int = 200) -> list[dict]:
    """Chia nội dung trang thành các đoạn có độ dài cố định.
    Đầu vào: page chứa markdown; size là số ký tự mỗi đoạn, overlap là số ký tự lặp lại giữa hai đoạn.
    Trả về danh sách chunk. Vùng lặp giúp giữ ngữ cảnh ở ranh giới; cách này có thể cắt giữa khối code."""
    body = page["markdown"]
    out, start, i = [], 0, 0
    while start < len(body):
        text = body[start:start + size]
        out.append(_chunk(page, i, page["title"], text))
        i += 1
        start += size - overlap
    return out


def heading_chunks(page: dict, max_chars: int = 2000) -> list[dict]:
    """Chia trang theo các mục Markdown, kèm đường dẫn tiêu đề (breadcrumb).
    Đầu vào: page và giới hạn max_chars cho phần nội dung mỗi đoạn; đầu ra: danh sách chunk.
    Heading ngoài khối ``` mở mục mới; dòng # trong khối code không phải heading.
    Breadcrumb gồm tên trang và các heading H2/H3 hiện tại; không lặp lại H1.
    Bỏ mục có nội dung rỗng. Mục dài được chia ở dòng trống thành các đoạn xấp xỉ max_chars,
    không cắt giữa khối code; mỗi đoạn giữ cùng breadcrumb.
    Dùng _chunk để tạo dữ liệu; text gồm breadcrumb, hai ký tự xuống dòng và nội dung.
    Khối đơn không có ranh giới an toàn có thể vượt max_chars để giữ nguyên nội dung."""
    if max_chars <= 0:
        raise ValueError("max_chars phải lớn hơn 0")

    chunks: list[dict] = []
    path: list[tuple[int, str]] = []
    section_lines: list[str] = []
    in_code = False

    def emit_section() -> None:
        """Chia nội dung mục hiện tại ở dòng trống ngoài code rồi xuất các chunk.
        Các chunk của một mục dùng cùng breadcrumb; mục rỗng không tạo chunk.
        """
        breadcrumb = " > ".join([page["title"]] + [title for _, title in path])
        blocks: list[str] = []
        block_lines: list[str] = []
        inside_code = False

        # Dòng trống trong code vẫn thuộc cùng khối, không dùng làm điểm cắt.
        for line in section_lines:
            if _FENCE.match(line.lstrip()):
                inside_code = not inside_code
            if not line.strip() and not inside_code:
                block = "\n".join(block_lines).strip("\n")
                if block.strip():
                    blocks.append(block)
                block_lines = []
            else:
                block_lines.append(line)
        block = "\n".join(block_lines).strip("\n")
        if block.strip():
            blocks.append(block)

        # Ghép các khối tới gần max_chars; không cắt đôi khối đơn quá dài.
        body = ""
        for block in blocks:
            combined = body + "\n\n" + block if body else block
            if body and len(combined) > max_chars:
                chunks.append(_chunk(page, len(chunks), breadcrumb, breadcrumb + "\n\n" + body))
                body = block
            else:
                body = combined
        if body:
            chunks.append(_chunk(page, len(chunks), breadcrumb, breadcrumb + "\n\n" + body))

    for line in page["markdown"].splitlines():
        if _FENCE.match(line.lstrip()):
            in_code = not in_code
            section_lines.append(line)
            continue

        heading = _HEADING.match(line) if not in_code else None
        if heading:
            # Nội dung cũ phải dùng breadcrumb cũ, nên xuất trước khi đổi path.
            emit_section()
            section_lines = []
            level = len(heading.group(1))
            title = heading.group(2).strip()
            # Bỏ heading ngang cấp hoặc sâu hơn; giữ các heading cha.
            while path and path[-1][0] >= level:
                path.pop()
            if level > 1:
                path.append((level, title))
        else:
            section_lines.append(line)

    # Mục cuối không có heading tiếp theo để kích hoạt việc xuất chunk.
    emit_section()
    return chunks


def _chunk(page: dict, i: int, breadcrumb: str, text: str) -> dict:
    """Đóng gói một đoạn văn bản thành dict dùng chung cho retrieval.
    page cung cấp slug, title, section; i tạo id riêng dạng slug#i.
    breadcrumb là đường dẫn tiêu đề; text là văn bản để lập chỉ mục và đưa cho model."""
    return {"id": f"{page['slug']}#{i}", "slug": page["slug"], "title": page["title"],
            "section": page.get("section", ""), "breadcrumb": breadcrumb, "text": text}


def build_chunks(strategy: str = "heading", pages: list[dict] | None = None) -> list[dict]:
    """Chia tất cả trang bằng chiến lược đã chọn và gộp thành một danh sách chunk.
    Nếu pages là None thì đọc corpus từ data/raw. strategy="heading" dùng heading_chunks;
    các giá trị khác dùng fixed_chunks."""
    pages = pages if pages is not None else load_pages()
    fn = heading_chunks if strategy == "heading" else fixed_chunks
    return [c for p in pages for c in fn(p)]


if __name__ == "__main__":
    for strategy in ("fixed", "heading"):
        chunks = build_chunks(strategy)
        sizes = sorted(len(c["text"]) for c in chunks)
        print(f"{strategy:8s} {len(chunks):5d} chunks, median {sizes[len(sizes) // 2]} chars, max {sizes[-1]}")
    sample = [c for c in build_chunks("heading") if c["slug"].endswith("pdf-export")][:3]
    for c in sample:
        print("\n---", c["id"], "|", c["breadcrumb"], "\n", c["text"][:300])
