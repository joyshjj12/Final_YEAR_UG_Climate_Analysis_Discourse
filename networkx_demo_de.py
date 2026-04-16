import os
import re
import spacy
import networkx as nx
import matplotlib.pyplot as plt
from itertools import combinations
from collections import Counter

# -------------------------------
# Load spaCy model
# -------------------------------
nlp = spacy.load("en_core_web_sm")

# -------------------------------
# Read dataset
# -------------------------------
DATA_DIR = "news_outlet"
FILE_NAME = "DTE_climate_news.txt"

with open(os.path.join(DATA_DIR, FILE_NAME), "r", encoding="utf-8") as f:
    raw_text = f.read()

# -------------------------------
# Split into articles
# -------------------------------
articles = re.split(r"\n\s*\n", raw_text)

print("Total articles:", len(articles))

# -------------------------------
# Extract cities per article
# -------------------------------
article_cities = []

for article in articles:
    doc = nlp(article)
    cities = set()

    for ent in doc.ents:
        if ent.label_ == "GPE":
            # heuristic: cities usually appear without country resolution
            if len(ent.text.split()) <= 2:
                cities.add(ent.text.strip())

    if len(cities) >= 2:
        article_cities.append(list(cities))

# -------------------------------
# Build City–City network
# -------------------------------
G = nx.Graph()

for cities in article_cities:
    for c1, c2 in combinations(cities, 2):
        if G.has_edge(c1, c2):
            G[c1][c2]["weight"] += 1
        else:
            G.add_edge(c1, c2, weight=1)

# -------------------------------
# Remove weak edges (noise)
# -------------------------------
MIN_EDGE_WEIGHT = 2

edges_to_remove = [
    (u, v) for u, v, d in G.edges(data=True)
    if d["weight"] < MIN_EDGE_WEIGHT
]

G.remove_edges_from(edges_to_remove)

print("Nodes (cities):", G.number_of_nodes())
print("Edges:", G.number_of_edges())

# -------------------------------
# Node importance (degree)
# -------------------------------
degree = dict(G.degree())
top_cities = sorted(degree.items(), key=lambda x: x[1], reverse=True)[:10]

print("\nTop cities by connectivity:")
for city, deg in top_cities:
    print(city, ":", deg)

# -------------------------------
# Visualization
# -------------------------------
plt.figure(figsize=(14, 10))

pos = nx.spring_layout(G, k=0.4, seed=42)

node_sizes = [degree[n] * 300 for n in G.nodes()]
edge_widths = [G[u][v]["weight"] for u, v in G.edges()]

nx.draw_networkx_nodes(
    G,
    pos,
    node_size=node_sizes,
    alpha=0.8
)

nx.draw_networkx_edges(
    G,
    pos,
    width=edge_widths,
    alpha=0.6
)

nx.draw_networkx_labels(
    G,
    pos,
    font_size=10
)

plt.title("City–City Co-occurrence Network in Climate News (Down To Earth)")
plt.axis("off")
plt.show()
