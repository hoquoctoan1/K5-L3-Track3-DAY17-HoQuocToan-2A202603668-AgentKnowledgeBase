"""Kiểm tra offline các ranh giới của similar_layer, không sửa bộ test chấm điểm."""
import networkx as nx
from kb.graph_build import similar_layer


def main():
    """Kiểm điều kiện cùng loại, số trang, chiều cạnh, trọng số và việc gọi lại."""
    g = nx.MultiDiGraph()
    for i in range(4):
        g.add_node(f"page:{i}", type="Page")
    for name, typ in (("a", "Feature"), ("b", "Feature"), ("c", "Method"), ("d", "Feature")):
        g.add_node(name, type=typ)
    for node, pages in (("a", [0, 1, 2]), ("b", [0, 1, 2, 3]), ("c", [0, 1, 2]), ("d", [0, 1])):
        for i in pages:
            # Dùng cả hai hướng dữ liệu; việc nhắc lại không được tăng số trang.
            g.add_edge(f"page:{i}", node, relation="MENTIONS")
            g.add_edge(node, f"page:{i}", relation="MENTIONED_IN")
    assert similar_layer(g) == 1
    assert g["a"]["b"]["SIMILAR_TO"]["weight"] == .75
    assert g["b"]["a"]["SIMILAR_TO"]["source"] == "similar"
    assert similar_layer(g) == 1
    assert sum(d.get("layer") == "similar" for *_, d in g.edges(data=True)) == 2
    assert similar_layer(g, min_jaccard=.9) == 0
    assert not any(d.get("layer") == "similar" for *_, d in g.edges(data=True))
    assert similar_layer(nx.MultiDiGraph()) == 0
    for kwargs in ({"min_jaccard": -1}, {"min_jaccard": 2}, {"min_pages": 0}):
        try:
            similar_layer(g, **kwargs)
        except ValueError:
            pass
        else:
            raise AssertionError(f"Expected validation error: {kwargs}")
    print("similar_layer: all offline checks passed")


if __name__ == "__main__":
    main()
