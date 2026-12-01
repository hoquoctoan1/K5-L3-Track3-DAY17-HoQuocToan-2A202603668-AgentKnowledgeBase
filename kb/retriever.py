"""Part 2b–2c — Tìm chunk liên quan bằng từ khóa BM25 và embedding tùy chọn.
BM25 phù hợp tên API chính xác, không cần key. Embedding biểu diễn ngữ nghĩa bằng vector,
bật qua EMBED_MODEL; hai bảng xếp hạng được gộp bằng RRF.
Luồng đọc: tokenize -> BM25 -> Retriever.search; RRF gộp thứ hạng nếu bật embedding.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
from collections import Counter
from functools import lru_cache

from . import config

STOP = set("""a an and are as at be by can do does for from how i if in into is it its of on or
that the their then there these this to was what when where which who why will with you your
my me we our not no yes""".split())


def tokenize(text: str) -> list[str]:
    """Tách văn bản thành token chữ thường để BM25 so khớp từ khóa.
    Giữ tên API đầy đủ, tách thêm theo dấu chấm và camelCase, đồng thời bỏ từ phổ biến trong STOP.
    Ví dụ setMapMode tạo các token setmapmode, set, map, mode.
    Trả về danh sách token; một từ có thể xuất hiện nhiều lần.
    """
    out = []
    for raw in re.findall(r"[A-Za-z0-9_]+(?:\.[A-Za-z0-9_]+)*", text):
        low = raw.lower()
        if low in STOP:
            continue
        out.append(low)
        parts = raw.split(".")
        if len(parts) > 1:
            out.extend(p.lower() for p in parts)
        for p in parts:
            camel = re.findall(r"[A-Z]+(?=[A-Z][a-z]|\d|\b)|[A-Z]?[a-z]+|[A-Z]+|\d+", p)
            if len(camel) > 1:
                out.extend(c.lower() for c in camel)
    return out


class BM25:
    """Bộ chấm điểm mức liên quan giữa truy vấn và tài liệu dựa trên từ khóa.
    Tài liệu đầu vào đã được tokenize. Từ hiếm có trọng số cao hơn;
    độ dài tài liệu và tần suất từ được điều chỉnh để hạn chế lợi thế của văn bản dài.
    """

    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        """Chuẩn bị thống kê cho BM25 từ danh sách tài liệu đã tách token.
        Lưu tf (số lần xuất hiện mỗi từ), len (độ dài từng tài liệu), avgdl (độ dài trung bình),
        và idf (trọng số theo độ hiếm). k1 điều khiển mức bão hòa tần suất; b điều chỉnh theo độ dài.
        """
        self.k1, self.b = k1, b
        self.docs = docs
        self.tf = [Counter(d) for d in docs]
        self.len = [len(d) for d in docs]
        self.avgdl = sum(self.len) / max(1, len(docs))
        df = Counter(t for d in docs for t in set(d))
        n = len(docs)
        # Công thức IDF có cộng 1 trong log để trọng số không âm
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: list[str]) -> list[float]:
        """Tính một điểm BM25 cho mỗi tài liệu, theo đúng thứ tự docs.
        Đầu vào query là danh sách token; đầu ra là danh sách số thực.
        Với mỗi token q: idf(q) * tf(q,D) * (k1+1) /
        (tf(q,D) + k1 * (1-b + b*len(D)/avgdl)); cộng đóng góp các token.
        Từ không có trong từ vựng đóng góp 0; mỗi token truy vấn chỉ được tính một lần.
        """
        # Vị trí điểm tương ứng với vị trí tài liệu trong self.docs.
        out = [0.0] * len(self.docs)
        if self.avgdl == 0:
            return out

        # Bỏ token truy vấn lặp để không khuếch đại điểm vì tokenize tạo từ trùng.
        for token in dict.fromkeys(query):
            idf = self.idf.get(token)
            if idf is None:
                continue
            for i, frequencies in enumerate(self.tf):
                frequency = frequencies.get(token, 0)
                if frequency == 0:
                    continue
                # Chuẩn hóa độ dài, sau đó cộng đóng góp của token vào tài liệu i.
                normalization = 1 - self.b + self.b * self.len[i] / self.avgdl
                out[i] += (
                    idf * frequency * (self.k1 + 1)
                    / (frequency + self.k1 * normalization)
                )
        return out

    def top(self, query: list[str], k: int) -> list[tuple[int, float]]:
        """Tính điểm truy vấn, sắp tài liệu theo điểm giảm dần và lấy tối đa k kết quả.
        Trả về các cặp (vị trí tài liệu, điểm); bỏ tài liệu có điểm không dương.
        """
        s = self.scores(query)
        ranked = sorted(range(len(s)), key=lambda i: -s[i])
        return [(i, s[i]) for i in ranked[:k] if s[i] > 0]


def rrf(rankings: list[list[int]], k: int = 60) -> list[tuple[int, float]]:
    """Gộp nhiều bảng xếp hạng bằng Reciprocal Rank Fusion (RRF).
    Đầu vào là các danh sách id, kết quả tốt nhất đứng trước; thứ hạng bắt đầu từ 1.
    Mỗi lần id xuất hiện đóng góp 1/(k+rank). Trả về các cặp (id, tổng điểm), giảm dần.
    k giúp làm dịu chênh lệch giữa các thứ hạng.
    Khi bằng điểm, giữ thứ tự id xuất hiện lần đầu; đầu vào rỗng trả về danh sách rỗng.
    """
    fused: dict[int, float] = {}
    for ranking in rankings:
        # enumerate bắt đầu từ 1 để kết quả đứng đầu đóng góp 1/(k+1).
        for rank, doc_id in enumerate(ranking, start=1):
            fused[doc_id] = fused.get(doc_id, 0.0) + 1.0 / (k + rank)

    # Sắp theo tổng điểm, không theo id hay điểm gốc của từng bộ tìm kiếm.
    return sorted(fused.items(), key=lambda item: item[1], reverse=True)


# --- Vector ngữ nghĩa (tùy chọn)
def _embed(texts: list[str]):
    """Đổi danh sách văn bản thành ma trận vector numpy kích thước (số văn bản, số chiều).
    Đọc cache .npy nếu có; nếu chưa có thì gọi API embedding tương thích OpenAI theo lô 64.
    Mỗi văn bản được cắt còn 8000 ký tự. Chuẩn hóa vector về độ dài gần 1 rồi lưu cache.
    """
    import numpy as np
    from openai import OpenAI

    key = hashlib.md5(json.dumps([config.EMBED_MODEL, texts]).encode()).hexdigest()[:16]
    path = config.CACHE_DIR / f"emb_{key}.npy"
    if path.exists():
        return np.load(path)
    client = OpenAI(base_url=os.getenv("EMBED_BASE_URL") or os.getenv("OPENAI_BASE_URL") or None,
                    api_key=os.getenv("EMBED_API_KEY") or os.getenv("OPENAI_API_KEY"))
    vecs = []
    for i in range(0, len(texts), 64):
        resp = client.embeddings.create(model=config.EMBED_MODEL, input=[t[:8000] for t in texts[i:i + 64]])
        vecs.extend(d.embedding for d in resp.data)
    arr = np.array(vecs, dtype="float32")
    arr /= np.linalg.norm(arr, axis=1, keepdims=True) + 1e-9
    np.save(path, arr)
    return arr


class Retriever:
    """Bộ tìm kiếm trên danh sách dict có trường text.
    Luôn tạo BM25; có thể kết hợp embedding bằng RRF nếu cấu hình bật.
    """

    def __init__(self, chunks: list[dict], use_embeddings: bool | None = None):
        """Lưu các chunk và tạo chỉ mục BM25 từ trường text.
        use_embeddings=None: quyết định theo EMBED_MODEL trong cấu hình.
        Nếu bật embedding, gọi _embed để tạo hoặc đọc vector từ cache; có thể cần API.
        """
        self.chunks = chunks
        self.bm25 = BM25([tokenize(c["text"]) for c in chunks])
        use = bool(config.EMBED_MODEL) if use_embeddings is None else use_embeddings
        self.vectors = _embed([c["text"] for c in chunks]) if use else None

    def search(self, query: str, k: int = 5) -> list[dict]:
        """Tìm tối đa k chunk liên quan đến query và thêm trường rank bắt đầu từ 1.
        Lấy ứng viên BM25 với độ sâu k*4. Nếu có vector, xếp thêm theo tích vô hướng
        (với vector đã chuẩn hóa) rồi hợp nhất hai danh sách bằng RRF.
        Nếu không có vector thì dùng trực tiếp thứ hạng BM25.
        """
        bm = [i for i, _ in self.bm25.top(tokenize(query), k * 4)]
        if self.vectors is not None:
            q = _embed([query])[0]
            dense = list((self.vectors @ q).argsort()[::-1][: k * 4])
            ranked = [i for i, _ in rrf([bm, [int(i) for i in dense]])]
        else:
            ranked = bm
        return [{**self.chunks[i], "rank": r + 1} for r, i in enumerate(ranked[:k])]


@lru_cache(maxsize=4)
def get_retriever(strategy: str = "heading") -> Retriever:
    """Tạo Retriever từ corpus đã chia chunk theo strategy.
    Decorator lru_cache giữ tối đa 4 bộ tìm kiếm trong bộ nhớ, tránh xây lại khi hỏi nhiều câu.
    """
    from .chunking import build_chunks
    return Retriever(build_chunks(strategy))


if __name__ == "__main__":
    import sys

    q = " ".join(sys.argv[1:]) or "How do I check WebGL support?"
    for strategy in ("fixed", "heading"):
        print(f"\n== {strategy}: {q}")
        for hit in get_retriever(strategy).search(q, 5):
            print(f"  {hit['rank']}. {hit['id']:55s} {hit['breadcrumb'][:60]}")
