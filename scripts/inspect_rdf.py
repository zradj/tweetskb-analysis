from rdflib import Graph
from collections import Counter

g = Graph()
g.parse("sample_50k.n3", format="n3")

pred_counts = Counter(str(p) for s, p, o in g)

for pred, cnt in pred_counts.most_common(30):
    print(cnt, pred)