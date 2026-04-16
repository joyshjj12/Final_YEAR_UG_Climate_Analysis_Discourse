# ============================================
# 🧠 Compare 3 Topic Modeling Techniques
# ============================================

import os
import re
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.decomposition import LatentDirichletAllocation, NMF
from bertopic import BERTopic

# -------------------------
# CONFIG
# -------------------------
BASE_DIR = "news_outlet"
FILES = ["DTE_climate_news.txt", "IE_climate_news.txt", "IT_climate_news.txt"]

# -------------------------
# LOAD & PREPROCESS DATA
# -------------------------
def load_articles():
    texts = []
    for file in FILES:
        path = os.path.join(BASE_DIR, file)
        with open(path, "r", encoding="utf-8") as f:
            content = f.read()
            # Split by double newline (headline + description)
            articles = re.split(r"\n\s*\n", content.strip())
            texts.extend(articles)
    return [t.strip() for t in texts if len(t.strip()) > 50]

def clean_text(text):
    text = re.sub(r"http\S+", "", text)  # remove URLs
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    return text.lower().strip()

texts = [clean_text(t) for t in load_articles()]
print(f"✅ Loaded {len(texts)} articles.")

# -------------------------
# 1️⃣ LDA (Statistical)
# -------------------------
cv = CountVectorizer(stop_words='english', max_df=0.9, min_df=2)
dtm = cv.fit_transform(texts)
lda = LatentDirichletAllocation(n_components=5, random_state=42)
lda.fit(dtm)

# print("\n🟠 LDA Topics:")
# for i, topic in enumerate(lda.components_):
#     words = [cv.get_feature_names_out()[index] for index in topic.argsort()[-10:]]
#     print(f"Topic {i+1}: {', '.join(words)}")

# # -------------------------
# # 2️⃣ NMF (TF-IDF Based)
# # -------------------------
# tfidf = TfidfVectorizer(stop_words='english', max_df=0.9, min_df=2)
# tfidf_matrix = tfidf.fit_transform(texts)
# nmf = NMF(n_components=5, random_state=42)
# nmf.fit(tfidf_matrix)

# print("\n🔵 NMF Topics:")
# for i, topic in enumerate(nmf.components_):
#     words = [tfidf.get_feature_names_out()[index] for index in topic.argsort()[-10:]]
#     print(f"Topic {i+1}: {', '.join(words)}")

# -------------------------
# 3️⃣ BERTopic (Contextual)
# -------------------------
print("\n🟢 BERTopic (this may take a few minutes)...")
topic_model = BERTopic(verbose=False, calculate_probabilities=True)
topics, probs = topic_model.fit_transform(texts)

topics, probs = topic_model.fit_transform(texts)
# -------------------------
# 📊 BERTopic Visualizations
# -------------------------
print("\n📈 Generating BERTopic visualizations...")

# 1️⃣ Topic overview (interactive map)
fig_overview = topic_model.visualize_topics()
fig_overview.write_html("visualization/bertopic_topics.html")

# 2️⃣ Hierarchical topic tree (clusters)
fig_hierarchy = topic_model.visualize_hierarchy()
fig_hierarchy.write_html("visualization/bertopic_hierarchy.html")

# 3️⃣ Topic probability distribution per document
fig_probs = topic_model.visualize_distribution(probs[0])
fig_probs.write_html("visualization/bertopic_doc_distribution.html")

# 4️⃣ Optionally, visualize top words per topic
fig_barchart = topic_model.visualize_barchart(top_n_topics=5)
fig_barchart.write_html("visualization/bertopic_barchart.html")

print("📊 BERTopic visualizations saved in 'visualization/' folder.")

print("\n🟢 BERTopic Topics:")
topic_info = topic_model.get_topic_info().head(5)
print(topic_info[["Topic", "Name"]])

# -------------------------
# SUMMARY
# -------------------------
print("\n✅ Comparison Summary:")
print("""
LDA → Good for statistical word co-occurrence (bag of words)
NMF → Better with sparse TF-IDF data and smaller corpora
BERTopic → Contextual and semantically rich, best for nuanced text
""")
# import os
# import numpy as np
# import pyLDAvis
# from sklearn.decomposition import LatentDirichletAllocation
# from sklearn.feature_extraction.text import CountVectorizer

# # Preprocessed texts
# # texts = [...]

# # 1️⃣ Document-Term Matrix
# vectorizer = CountVectorizer(stop_words='english', max_df=0.9, min_df=2)
# dtm = vectorizer.fit_transform(texts)

# # 2️⃣ Fit LDA
# lda = LatentDirichletAllocation(n_components=5, random_state=42)
# lda.fit(dtm)

# # 3️⃣ Prepare distributions
# topic_term_dists = lda.components_ / lda.components_.sum(axis=1)[:, None]  # normalize
# doc_topic_dists = lda.transform(dtm)  # n_docs x n_topics
# vocab = vectorizer.get_feature_names_out()
# term_frequency = np.array(dtm.sum(axis=0)).flatten()
# doc_lengths = np.array(dtm.sum(axis=1)).flatten()  # number of words per doc

# # 4️⃣ Prepare pyLDAvis data
# lda_vis = pyLDAvis.prepare(
#     topic_term_dists=topic_term_dists,
#     doc_topic_dists=doc_topic_dists,
#     vocab=vocab,
#     term_frequency=term_frequency,
#     doc_lengths=doc_lengths
# )

# # 5️⃣ Save visualization
# output_dir = "visualization"
# os.makedirs(output_dir, exist_ok=True)
# save_path = os.path.join(output_dir, "lda_visualization.html")
# pyLDAvis.save_html(lda_vis, save_path)

# print(f"📊 LDA visualization saved as {save_path}")


# ... after pyLDAvis.save_html(...)
# print(f"📊 LDA visualization saved as {save_path}")

# =============================
# 🔗 LDA Inter-topic Graph
# =============================
# -------------------------------
# 🔍 Find Overlapping Words
# -------------------------------

import networkx as nx
import matplotlib.pyplot as plt
from sklearn.metrics.pairwise import cosine_similarity
top_n = 15  # number of top words per topic
feature_names = cv.get_feature_names_out()
G = nx.Graph()
# Build a dictionary: topic -> top words
topic_words = {
    f"Topic {i+1}": [feature_names[j] for j in lda.components_[i].argsort()[-top_n:][::-1]]
    for i in range(lda.n_components)
}

# Compute overlaps for each edge
edge_labels = {}
for (t1, t2) in G.edges():
    overlap = set(topic_words[t1]).intersection(topic_words[t2])
    if overlap:
        edge_labels[(t1, t2)] = ", ".join(sorted(list(overlap))[:3])  # show up to 3 words
    else:
        edge_labels[(t1, t2)] = "—"

# Draw graph with overlap labels
pos = nx.spring_layout(G, seed=42)
plt.figure(figsize=(8, 7))
nx.draw(G, pos, with_labels=True, node_color='orange', node_size=2000, font_size=10)
nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, font_size=8)
plt.title("🔗 LDA Inter-topic Similarity Graph (with overlapping words)")
plt.show()
