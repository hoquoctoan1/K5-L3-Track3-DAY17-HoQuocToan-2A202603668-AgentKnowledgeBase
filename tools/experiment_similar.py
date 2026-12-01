"""Kiểm tra lớp SIMILAR_TO và đo riêng biến thể, giữ nguyên benchmark/graph gốc."""
import contextlib
import io
import json
import os
import random

import networkx as nx

from kb import benchmark, config, graph_build, graph_rag


def main():
    """Lưu graph mở rộng riêng, lấy mẫu 20 cặp và chạy lại graph/hybrid trên câu nhiều bước."""
    path = config.OUT / "similar_experiment.json"
    if path.exists():
        raise SystemExit("Đã có kết quả; không ghi đè lượt trước")
    g = graph_build.load()
    base_edges = g.number_of_edges()
    pair_count = graph_build.similar_layer(g)
    pairs = []
    for u, v, d in g.edges(data=True):
        if d.get("layer") != "similar" or u >= v:
            continue
        def pages(node):
            """Tập trang từ MENTIONS và MENTIONED_IN của một thực thể."""
            return {a for a,_,e in g.in_edges(node,data=True) if e.get('relation')=='MENTIONS'} | {b for _,b,e in g.out_edges(node,data=True) if e.get('relation')=='MENTIONED_IN'}
        a,b = pages(u),pages(v)
        pairs.append({"u":u,"v":v,"left":g.nodes[u]['label'],"right":g.nodes[v]['label'],
                      "type":g.nodes[u]['type'],"weight":d['weight'],
                      "left_pages":sorted(a),"right_pages":sorted(b),"shared_pages":sorted(a&b)})
    pairs.sort(key=lambda p:(p['u'],p['v']))
    sample = random.Random(17).sample(pairs,min(20,len(pairs)))
    (config.OUT / "graph_similar.json").write_text(json.dumps(nx.node_link_data(g,edges='edges',**graph_build._ENDPOINTS),ensure_ascii=False),encoding='utf-8')
    data={"pair_count":pair_count,"added_edges":g.number_of_edges()-base_edges,
          "baseline_edges":base_edges,"extended_edges":g.number_of_edges(),
          "min_pages":3,"min_jaccard":.5,"seed":17,"sample":sample,"results":[],
          "model":config.MODEL_STRONG,"facts_policy":"SIMILAR_TO used for traversal only, not asserted as semantic facts"}
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
    os.environ['LLM_NO_CACHE']='1'
    config.EMBED_MODEL=''
    graph_rag.graph=lambda:g
    questions=[q for q in benchmark.load_questions() if q['type'] in ('multi_hop','cross_component')]
    for q in questions:
        for system in ('graph','hybrid'):
            print(f"SIMILAR_TO: {system} {q['id']}",flush=True)
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    row=benchmark.run_one(system,lambda question:graph_rag.answer(question,hybrid=system=='hybrid'),q)
            except Exception as exc:
                print('Failed:',type(exc).__name__,flush=True)
                raise SystemExit(1)
            if row['error']:
                raise SystemExit('System error; not saving provider error details.')
            data['results'].append(row)
            path.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
            print('score=',row['score'],'recall=',row['recall'],flush=True)
    print('Similar pairs:',pair_count,'; sample and results:',path,flush=True)


if __name__=='__main__':
    main()
