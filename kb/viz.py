"""Công cụ tùy chọn: vẽ một phần đồ thị thành out/graph.html để mở bằng trình duyệt.
Chạy: python -m kb.viz --entity "map mode" --hops 2.
Màu thể hiện loại node, nhãn cạnh thể hiện quan hệ; bấm cạnh xem bằng chứng.
HTML tải vis-network từ CDN nên cần mạng để hiển thị thư viện.
"""
from __future__ import annotations

import argparse
import json

from . import config
from .graph_build import canon, load

COLORS = {"Page": "#9aa5b1", "Section": "#cbd2d9", "Symbol": "#3e7cb1", "Object": "#1f4e79",
          "Feature": "#e07a5f", "Method": "#3e7cb1", "Option": "#81b29a", "Event": "#f2cc8f",
          "Library": "#b56576", "Mode": "#6d597a", "Component": "#e09f3e", "Value": "#999999"}
HIDE = {"IN_SECTION", "NEXT", "MEMBER_OF", "MENTIONS", "RELATED"}

HTML = """<!doctype html><html><head><meta charset="utf-8"><title>Graph Nexus KG</title>
<script src="https://unpkg.com/vis-network@9.1.9/standalone/umd/vis-network.min.js"></script>
<style>body{margin:0;font-family:sans-serif}#g{width:100vw;height:100vh}
#info{position:fixed;top:8px;left:8px;background:#fff;padding:6px 10px;border:1px solid #ccc;max-width:40vw;font-size:13px}</style>
</head><body><div id="info">__TITLE__ — click an edge to see its evidence</div><div id="g"></div><script>
const nodes = new vis.DataSet(__NODES__), edges = new vis.DataSet(__EDGES__);
const net = new vis.Network(document.getElementById('g'), {nodes, edges},
  {physics:{stabilization:{iterations:200}}, edges:{arrows:'to', font:{size:9, align:'middle'}}, nodes:{shape:'dot', size:10}});
net.on('click', p => { if (p.edges.length) { const e = edges.get(p.edges[0]);
  document.getElementById('info').innerText = e.title || e.label; } });
</script></body></html>"""


def subgraph_nodes(g, entity: str | None, hops: int) -> set[str]:
    """Chọn tập node để vẽ từ đồ thị g.
    Không có entity: lấy hai đầu các cạnh LLM, nếu không có thì lấy các node Page.
    Có entity: tìm nhãn chứa tên chuẩn hóa rồi mở rộng cả hai chiều tối đa hops bước,
    bỏ các quan hệ trong HIDE. Trả về tập id node.
    """
    if not entity:
        return {n for u, v, d in g.edges(data=True) if d.get("layer") == "llm" for n in (u, v)} \
            or {n for n, d in g.nodes(data=True) if d.get("type") == "Page"}
    key = canon(entity)
    frontier = {n for n, d in g.nodes(data=True) if key in canon(d.get("label", ""))}
    keep = set(frontier)
    for _ in range(hops):
        nxt = set()
        for n in frontier:
            for u, v, d in list(g.out_edges(n, data=True)) + list(g.in_edges(n, data=True)):
                if d["relation"] not in HIDE:
                    nxt.add(v if u == n else u)
        frontier = nxt - keep
        keep |= nxt
    return keep


def render(entity: str | None = None, hops: int = 2, out=None) -> str:
    """Đọc đồ thị, chọn vùng cần vẽ, chuyển node/cạnh thành JSON cho mẫu HTML.
    Ẩn quan hệ trong HIDE, đặt màu theo loại node; bấm cạnh để xem nguồn/evidence.
    Ghi file out hoặc mặc định out/graph.html, trả về chuỗi đường dẫn và số node/cạnh.
    Trang HTML dùng thư viện vis-network qua CDN nên trình duyệt cần mạng để tải thư viện.
    """
    g = load()
    keep = subgraph_nodes(g, entity, hops)
    nodes = [{"id": n, "label": d.get("label", n)[:40], "color": COLORS.get(d.get("type"), "#888"),
              "title": f"{d.get('type')}: {n}"} for n, d in g.nodes(data=True) if n in keep]
    edges = [{"from": u, "to": v, "label": d["relation"],
              "title": f"{d['relation']} [{d.get('source', '')}] {d.get('evidence', '')}"}
             for u, v, d in g.edges(data=True) if u in keep and v in keep and d["relation"] not in HIDE]
    title = f"entity '{entity}', {hops} hops" if entity else "semantic layer"
    html = HTML.replace("__NODES__", json.dumps(nodes)).replace("__EDGES__", json.dumps(edges)).replace("__TITLE__", title)
    path = out or config.OUT / "graph.html"
    path.write_text(html, encoding="utf-8")
    return f"{path}  ({len(nodes)} nodes, {len(edges)} edges)"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--entity")
    ap.add_argument("--hops", type=int, default=2)
    args = ap.parse_args()
    print(render(args.entity, args.hops))
