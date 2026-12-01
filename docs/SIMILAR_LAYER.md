# SIMILAR_TO: experiment and review

137 same-type pairs, 274 directed edges; 1,027 nodes / 4,016 edges in the separate extended graph.

Default graph.json and the 150-pair benchmark remain the baseline without similarity edges.

## Method

- At least 3 distinct pages per entity; Jaccard >= 0.5; both directions; rounded weight.
- Relations MENTIONS and MENTIONED_IN define document membership. Duplicate mentions do not inflate counts.
- Similarity is used for traversal only; co-occurrence is not asserted as semantic evidence.
- Random sample seed 17; functional-family judgments below are AI-assisted, not independent human labels.

## Sample of 20 pairs

| Left | Right | Jaccard | Same functional family? |
|---|---|---:|---|
| Graph.neighbours | GraphNexus.paths | 0.50 | No |
| Chart.viewOptions | Combo.open | 0.50 | No |
| Chart.merge | Map.options | 0.50 | No |
| Chart.setItem | Combo.transfer | 0.50 | No |
| Chart.merge | Combo.combine | 0.50 | No |
| Chart.each | Combo.close | 0.50 | No |
| Chart.merge | Chart.viewOptions | 0.50 | No |
| Chart.arrange | Combo.arrange | 1.00 | Yes |
| Chart.animateProperties | Chart.arrange | 1.00 | No |
| Chart.hide | Combo.arrange | 0.50 | No |
| Chart.show | Combo.close | 0.60 | No |
| Chart.viewOptions | Combo.transfer | 0.50 | No |
| Chart.hide | Combo.close | 0.50 | No |
| Combo.open | Map | 0.50 | No |
| Chart.options | Map.options | 0.50 | Yes |
| Chart.viewCoordinates | Chart.worldCoordinates | 1.00 | Yes |
| Chart.camera | Chart.viewCoordinates | 0.75 | No |
| Chart.animateProperties | Combo.close | 1.00 | No |
| Chart.filter | Chart.hide | 0.50 | Yes |
| Chart.each | Chart.graph | 0.75 | No |

4/20 = 20% under the stated functional-family criterion. This is not interchangeability, and the sample is too small to generalize confidently.

## Fresh API comparison

| System | Baseline mean score | With similarity | Mean gold-page recall |
|---|---:|---:|---:|
| graph | 71.43% | 71.43% | 85.71% in both |
| hybrid | 85.71% | 78.57% | 92.86% in both |

Seven multi_hop / cross_component questions, two systems, 14 fresh API runs; gpt-6-luna, reasoning none. The baseline is the previous benchmark run, so generation/judge variability is confounded with the graph change. No accuracy improvement is established. The full default benchmark remains unchanged.

## Reproduce

```powershell
python -m tools.experiment_similar
```

The script refuses to overwrite an existing result. Local detailed outputs are out/similar_experiment.json and out/graph_similar.json (generated, not submitted).
The API/function descriptions were checked in data/raw/graph-nexus-api-signatures.md. Optional embedding similarity comparison was not run.
