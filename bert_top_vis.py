# ======================================
# BERTopic Full Visualization Report (HTML Export)
# ======================================

import os
import re
from bertopic import BERTopic
from sentence_transformers import SentenceTransformer
import matplotlib.pyplot as plt
from nltk.corpus import stopwords
import nltk

# ----------------------------
# 0️⃣ Download NLTK stopwords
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
    # Remove stopwords
    text = " ".join([word for word in text.split() if word not in stop_words])
    return text

docs = [clean_text(doc) for doc in load_articles()]
print(f"✅ Loaded {len(docs)} articles.")
print(f"Number of documents: {len(docs)}")
print(docs[:5])

# ----------------------------
# 2️⃣ Fit BERTopic Model from Scratch
# ----------------------------
# Step 1: Create embedding model
embedding_model = SentenceTransformer('all-MiniLM-L6-v2')

# Step 2: Initialize BERTopic
topic_model = BERTopic(language="english", calculate_probabilities=True, verbose=True)

# Step 3: Fit the model with documents and embeddings
embeddings = embedding_model.encode(docs, show_progress_bar=True)
topics, probs = topic_model.fit_transform(docs, embeddings)

# Check topics assigned
print(f"Unique topics assigned: {set(topics)}")

# ----------------------------
# 3️⃣ Topic Frequency Bar Chart (Matplotlib)
# ----------------------------
topic_freq = topic_model.get_topic_info()

plt.figure(figsize=(10,6))
plt.bar(topic_freq.Topic.astype(str), topic_freq.Count, color='skyblue')
plt.title("Topic Frequency Distribution")
plt.xlabel("Topic ID")
plt.ylabel("Number of Documents")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("topic_frequency.png")  # still saves PNG
plt.show()

# ----------------------------
# 4️⃣ Hierarchical Cluster Map (HTML)
# ----------------------------
if len(topic_model.get_topics()) > 0 and any(t != -1 for t in topics):
    fig_hierarchy = topic_model.visualize_hierarchy(top_n_topics=None)
    fig_hierarchy.write_html("topic_hierarchy.html")
    fig_hierarchy.show()
else:
    print("Skipped hierarchy visualization: No valid topics.")

# ----------------------------
# 5️⃣ 2D Embedding Scatter Plot (HTML)
# ----------------------------
if len(topic_model.get_topics()) > 0 and any(t != -1 for t in topics):
    fig_topics = topic_model.visualize_topics()
    fig_topics.write_html("topics_2D_scatter.html")
    fig_topics.show()
else:
    print("Skipped 2D scatter visualization: No valid topics.")

# ----------------------------
# 6️⃣ Topic Word Distribution (HTML)
# ----------------------------
if len(topic_model.get_topics()) > 0 and any(t != -1 for t in topics):
    fig_barchart = topic_model.visualize_barchart(top_n_topics=5)
    fig_barchart.write_html("topic_top_words.html")
    fig_barchart.show()
else:
    print("Skipped topic word distribution visualization: No valid topics.")

# ----------------------------
# 7️⃣ Intertopic / Document Scatter (Optional HTML)
# ----------------------------
try:
    if len(topic_model.get_topics()) > 0 and any(t != -1 for t in topics):
        fig_docs = topic_model.visualize_documents(docs, embeddings=embeddings)
        fig_docs.write_html("document_topic_scatter.html")
        fig_docs.show()
    else:
        print("Skipped document scatter plot: No valid topics.")
except Exception as e:
    print("Skipped document scatter plot due to exception:", e)

print("✅ All visualizations exported as HTML files and ready for interactive viewing.")
