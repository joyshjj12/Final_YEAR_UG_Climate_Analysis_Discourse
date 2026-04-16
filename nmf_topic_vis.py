# ======================================
# NMF Full Visualization Report (HTML Export)
# Compatible with pyLDAvis >= 4.x
# ======================================

import os
import re
import nltk
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pyLDAvis

from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import NMF

# ----------------------------
# 0️⃣ Download NLTK Stopwords
# ----------------------------
nltk.download("stopwords")
stop_words = set(stopwords.words("english"))

# ----------------------------
# 1️⃣ Load and Clean Data
# ----------------------------
BASE_DIR = "news_outlet"
FILES = ["DTE_climate_news.txt", "IE_climate_news.txt", "IT_climate_news.txt"]

def load_articles():
    texts = []
    for file in FILES:
        path = os.path.join(BASE_DIR, file)
        with open(path, "r", encoding="utf-8") as f:
            content = f.read()
            articles = re.split(r"\n\s*\n", content.strip())
            texts.extend(articles)
    return [t.strip() for t in texts if len(t.strip()) > 50]

def clean_text(text):
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    text = text.lower().strip()
    text = " ".join([word for word in text.split() if word not in stop_words])
    return text

docs = [clean_text(doc) for doc in load_articles()]
print(f"✅ Loaded {len(docs)} articles.")
print(f"Number of documents: {len(docs)}")
print(docs[:5])

# ----------------------------
# 2️⃣ Vectorization (TF-IDF)
# ----------------------------
vectorizer = TfidfVectorizer(
    max_df=0.95,
    min_df=2,
    stop_words="english"
)
dtm = vectorizer.fit_transform(docs)
feature_names = vectorizer.get_feature_names_out()

# ----------------------------
# 3️⃣ Fit NMF Model
# ----------------------------
num_topics = 8  # Adjust as needed
nmf_model = NMF(
    n_components=num_topics,
    random_state=42,
    init="nndsvda",
    max_iter=400
)
nmf_model.fit(dtm)
print("✅ NMF model trained successfully.")

# ----------------------------
# 4️⃣ Display Top Words per Topic
# ----------------------------
def display_topics(model, feature_names, num_top_words=10):
    topic_data = []
    for topic_idx, topic in enumerate(model.components_):
        top_words = [feature_names[i] for i in topic.argsort()[:-num_top_words - 1:-1]]
        topic_data.append((topic_idx, ", ".join(top_words)))
        print(f"\n🧩 Topic {topic_idx}: {', '.join(top_words)}")
    return pd.DataFrame(topic_data, columns=["Topic ID", "Top Words"])

topic_df = display_topics(nmf_model, feature_names)
topic_df.to_csv("nmf_topic_keywords.csv", index=False)
print("✅ Saved topic keywords as nmf_topic_keywords.csv")

# ----------------------------
# 5️⃣ Topic Frequency Bar Chart (Matplotlib)
# ----------------------------
topic_distribution = nmf_model.transform(dtm).argmax(axis=1)
topic_counts = pd.Series(topic_distribution).value_counts().sort_index()

plt.figure(figsize=(10,6))
plt.bar(topic_counts.index.astype(str), topic_counts.values, color="lightcoral")
plt.title("Topic Frequency Distribution (NMF)")
plt.xlabel("Topic ID")
plt.ylabel("Number of Documents")
plt.tight_layout()
plt.savefig("nmf_topic_frequency.png")
plt.show()

# ----------------------------
# 6️⃣ pyLDAvis Interactive Visualization (HTML)
# ----------------------------
try:
    print("⚙️ Preparing pyLDAvis interactive visualization (modern version)...")
    topic_term_dists = nmf_model.components_ / nmf_model.components_.sum(axis=1)[:, np.newaxis]
    doc_topic_dists = nmf_model.transform(dtm)
    doc_topic_dists = doc_topic_dists / doc_topic_dists.sum(axis=1)[:, np.newaxis]
    doc_lengths = np.array(dtm.sum(axis=1)).flatten()
    vocab = vectorizer.get_feature_names_out()
    term_frequency = np.array(dtm.sum(axis=0)).flatten()

    nmf_vis = pyLDAvis.prepare(
        topic_term_dists=topic_term_dists,
        doc_topic_dists=doc_topic_dists,
        doc_lengths=doc_lengths,
        vocab=vocab,
        term_frequency=term_frequency
    )

    pyLDAvis.save_html(nmf_vis, "nmf_visualization.html")
    print("✅ Saved interactive NMF visualization as 'nmf_visualization.html'")

except Exception as e:
    print("⚠️ Skipped pyLDAvis visualization due to error:", e)

# ----------------------------
# 7️⃣ Top Words Bar Charts per Topic (HTML)
# ----------------------------
try:
    from plotly import graph_objs as go

    os.makedirs("topic_word_barcharts", exist_ok=True)
    for topic_idx, topic in enumerate(nmf_model.components_):
        top_indices = topic.argsort()[:-11:-1]
        words = [feature_names[i] for i in top_indices]
        weights = topic[top_indices]

        fig = go.Figure([go.Bar(x=words, y=weights, marker_color="indianred")])
        fig.update_layout(
            title=f"Top 10 Words for Topic {topic_idx}",
            xaxis_title="Words",
            yaxis_title="Weight",
            template="simple_white"
        )
        html_path = f"topic_word_barcharts/topic_{topic_idx}.html"
        fig.write_html(html_path)
        print(f"✅ Saved {html_path}")
except Exception as e:
    print("⚠️ Skipped per-topic bar charts due to:", e)

print("🎯 All NMF visualizations and reports exported successfully.")
