# # ======================================
# # LDA Full Visualization Report (HTML Export)
# # Compatible with pyLDAvis >= 4.x
# # ======================================

# import os
# import re
# import nltk
# import matplotlib.pyplot as plt
# import pandas as pd

# from nltk.corpus import stopwords
# from sklearn.feature_extraction.text import CountVectorizer
# from sklearn.decomposition import LatentDirichletAllocation
# import pyLDAvis

# # ----------------------------
# # 0️⃣ Download NLTK Stopwords
# # ----------------------------
# nltk.download("stopwords")
# stop_words = set(stopwords.words("english"))

# # ----------------------------
# # 1️⃣ Load and Clean Data
# # ----------------------------
# BASE_DIR = "news_outlet"
# FILES = ["DTE_climate_news.txt", "IE_climate_news.txt", "IT_climate_news.txt"]

# def load_articles():
#     texts = []
#     for file in FILES:
#         path = os.path.join(BASE_DIR, file)
#         with open(path, "r", encoding="utf-8") as f:
#             content = f.read()
#             articles = re.split(r"\n\s*\n", content.strip())
#             texts.extend(articles)
#     return [t.strip() for t in texts if len(t.strip()) > 50]

# def clean_text(text):
#     text = re.sub(r"http\S+", "", text)
#     text = re.sub(r"[^a-zA-Z\s]", "", text)
#     text = text.lower().strip()
#     text = " ".join([word for word in text.split() if word not in stop_words])
#     return text

# docs = [clean_text(doc) for doc in load_articles()]
# print(f"✅ Loaded {len(docs)} articles.")
# print(f"Number of documents: {len(docs)}")
# print(docs[:3])

# # ----------------------------
# # 2️⃣ Vectorization
# # ----------------------------
# vectorizer = CountVectorizer(
#     max_df=0.95,
#     min_df=2,
#     stop_words="english"
# )
# dtm = vectorizer.fit_transform(docs)

# # ----------------------------
# # 3️⃣ Fit LDA Model
# # ----------------------------
# num_topics = 8  # You can tune this number
# lda_model = LatentDirichletAllocation(
#     n_components=num_topics,
#     random_state=42,
#     learning_method="batch"
# )
# lda_model.fit(dtm)

# # ----------------------------
# # 4️⃣ Display Top Words per Topic
# # ----------------------------
# def display_topics(model, feature_names, num_top_words=10):
#     for topic_idx, topic in enumerate(model.components_):
#         print(f"\n🧩 Topic {topic_idx}:")
#         print(", ".join([feature_names[i] for i in topic.argsort()[:-num_top_words - 1:-1]]))

# feature_names = vectorizer.get_feature_names_out()
# display_topics(lda_model, feature_names)

# # ----------------------------
# # 5️⃣ Topic Distribution Bar Chart
# # ----------------------------
# topic_distribution = lda_model.transform(dtm).argmax(axis=1)
# topic_counts = pd.Series(topic_distribution).value_counts().sort_index()

# plt.figure(figsize=(10,6))
# plt.bar(topic_counts.index.astype(str), topic_counts.values, color="skyblue")
# plt.title("Topic Frequency Distribution (LDA)")
# plt.xlabel("Topic ID")
# plt.ylabel("Number of Documents")
# plt.tight_layout()
# plt.savefig("lda_topic_frequency.png")
# plt.show()

# # ----------------------------
# # 6️⃣ Interactive pyLDAvis Visualization (HTML)
# # ----------------------------
# print("⚙️ Preparing pyLDAvis visualization (modern version)...")
# lda_vis = pyLDAvis.prepare(
#     topic_model=lda_model,
#     doc_term_matrix=dtm,
#     vectorizer=vectorizer
# )
# pyLDAvis.save_html(lda_vis, "lda_visualization.html")
# print("✅ Saved interactive LDA visualization as 'lda_visualization.html'")

# print("🎯 All visualizations exported successfully.")



# ======================================
# LDA Full Visualization Report (HTML Export)
# Compatible with pyLDAvis >= 4.x
# ======================================

# import os
# import re
# import nltk
# import matplotlib.pyplot as plt
# import pandas as pd

# from nltk.corpus import stopwords
# from sklearn.feature_extraction.text import CountVectorizer
# from sklearn.decomposition import LatentDirichletAllocation
# import pyLDAvis

# # ----------------------------
# # 0️⃣ Download NLTK Stopwords
# # ----------------------------
# nltk.download("stopwords")

# # Base stopwords (NLTK)
# stop_words = set(stopwords.words("english"))

# # Custom stopwords for news / scraped data
# custom_stopwords = {
#     "description",
#     "link",
#     "links",
#     "http",
#     "https",
#     "www",
#     "title"
# }

# # Merge stopwords
# stop_words = stop_words.union(custom_stopwords)

# # ----------------------------
# # 1️⃣ Load and Clean Data
# # ----------------------------
# BASE_DIR = "news_outlet"
# FILES = [
#     "DTE_climate_news_live.txt",
#     "IE_climate_news.txt",
#     "IT_climate_news.txt"
# ]

# def load_articles():
#     texts = []
#     for file in FILES:
#         path = os.path.join(BASE_DIR, file)
#         with open(path, "r", encoding="utf-8") as f:
#             content = f.read()
#             articles = re.split(r"\n\s*\n", content.strip())
#             texts.extend(articles)
#     return [t.strip() for t in texts if len(t.strip()) > 50]

# def clean_text(text):
#     text = re.sub(r"http\S+", "", text)  # remove URLs
#     text = re.sub(r"[^a-zA-Z\s]", "", text)
#     text = text.lower().strip()
#     text = " ".join(
#         word for word in text.split()
#         if word not in stop_words
#     )
#     return text

# docs = [clean_text(doc) for doc in load_articles()]

# print(f"✅ Loaded {len(docs)} articles.")
# print(f"Number of documents: {len(docs)}")
# print("Sample cleaned docs:\n", docs[:3])

# # ----------------------------
# # 2️⃣ Vectorization
# # ----------------------------
# vectorizer = CountVectorizer(
#     max_df=0.95,
#     min_df=2,
#     stop_words=list(stop_words)   # combined stopwords
# )

# dtm = vectorizer.fit_transform(docs)

# # ----------------------------
# # 3️⃣ Fit LDA Model
# # ----------------------------
# num_topics = 8  # tune if needed

# lda_model = LatentDirichletAllocation(
#     n_components=num_topics,
#     random_state=42,
#     learning_method="batch"
# )

# lda_model.fit(dtm)

# # ----------------------------
# # 4️⃣ Display Top Words per Topic
# # ----------------------------
# def display_topics(model, feature_names, num_top_words=10):
#     for topic_idx, topic in enumerate(model.components_):
#         print(f"\n🧩 Topic {topic_idx}:")
#         print(
#             ", ".join(
#                 feature_names[i]
#                 for i in topic.argsort()[:-num_top_words - 1:-1]
#             )
#         )

# feature_names = vectorizer.get_feature_names_out()
# display_topics(lda_model, feature_names)

# # ----------------------------
# # 5️⃣ Topic Distribution Bar Chart
# # ----------------------------
# topic_distribution = lda_model.transform(dtm).argmax(axis=1)
# topic_counts = (
#     pd.Series(topic_distribution)
#     .value_counts()
#     .sort_index()
# )

# plt.figure(figsize=(10, 6))
# plt.bar(
#     topic_counts.index.astype(str),
#     topic_counts.values
# )
# plt.title("Topic Frequency Distribution (LDA)")
# plt.xlabel("Topic ID")
# plt.ylabel("Number of Documents")
# plt.tight_layout()
# plt.savefig("lda_topic_frequency.png")
# plt.show()

# # ----------------------------
# # 6️⃣ Interactive pyLDAvis Visualization (HTML)
# # ----------------------------
# import pyLDAvis
# import pyLDAvis.sklearn

# print("⚙️ Preparing pyLDAvis visualization...")

# lda_vis = pyLDAvis.sklearn.prepare(
#     lda_model,
#     dtm,
#     vectorizer,
#     mds="tsne"   # optional but nicer visualization
# )

# pyLDAvis.save_html(lda_vis, "lda_visualization.html")

# print("✅ Saved interactive LDA visualization as 'lda_visualization.html'")

# print("🎯 All visualizations exported successfully.")
















# import os
# import re
# import nltk
# import matplotlib.pyplot as plt
# import pandas as pd
# import numpy as np

# from nltk.corpus import stopwords
# from sklearn.feature_extraction.text import CountVectorizer
# from sklearn.decomposition import LatentDirichletAllocation
# import pyLDAvis
# # New compatibility path for pyLDAvis >= 3.4.0
# import pyLDAvis.lda_model 

# # ----------------------------
# # 0️⃣ Download NLTK Stopwords
# # ----------------------------
# nltk.download("stopwords")

# # Base stopwords (NLTK)
# stop_words = set(stopwords.words("english"))

# # Custom stopwords for news / scraped data
# # Added 'date', 'summary', 'read', 'more' to clean up Topic 7
# custom_stopwords = {
#     "description", "link", "links", "http", "https", "www", 
#     "title", "date", "summary", "read", "more", "said", "also"
# }

# # Merge stopwords
# stop_words = stop_words.union(custom_stopwords)

# # ----------------------------
# # 1️⃣ Load and Clean Data
# # ----------------------------
# BASE_DIR = "news_outlet"
# FILES = [
#     "DTE_climate_news_live.txt"
# ]

# def load_articles():
#     texts = []
#     if not os.path.exists(BASE_DIR):
#         print(f"❌ Error: Directory '{BASE_DIR}' not found.")
#         return []
    
#     for file in FILES:
#         path = os.path.join(BASE_DIR, file)
#         if os.path.exists(path):
#             with open(path, "r", encoding="utf-8") as f:
#                 content = f.read()
#                 # Split by double newline to separate articles
#                 articles = re.split(r"\n\s*\n", content.strip())
#                 texts.extend(articles)
#         else:
#             print(f"⚠️ Warning: File {file} not found.")
            
#     return [t.strip() for t in texts if len(t.strip()) > 50]

# def clean_text(text):
#     text = re.sub(r"http\S+", "", text)  # remove URLs
#     text = re.sub(r"[^a-zA-Z\s]", "", text)
#     text = text.lower().strip()
#     text = " ".join(
#         word for word in text.split()
#         if word not in stop_words
#     )
#     return text

# raw_docs = load_articles()
# docs = [clean_text(doc) for doc in raw_docs]

# print(f"✅ Loaded {len(docs)} articles.")

# # ----------------------------
# # 2️⃣ Vectorization
# # ----------------------------
# vectorizer = CountVectorizer(
#     max_df=0.95,
#     min_df=2,
#     stop_words=list(stop_words)
# )

# dtm = vectorizer.fit_transform(docs)

# # ----------------------------
# # 3️⃣ Fit LDA Model
# # ----------------------------
# num_topics = 8 

# lda_model = LatentDirichletAllocation(
#     n_components=num_topics,
#     random_state=42,
#     learning_method="batch"
# )

# lda_model.fit(dtm)

# # ----------------------------
# # 4️⃣ Display Top Words per Topic
# # ----------------------------
# feature_names = vectorizer.get_feature_names_out()

# def display_topics(model, feature_names, num_top_words=10):
#     for topic_idx, topic in enumerate(model.components_):
#         print(f"\n🧩 Topic {topic_idx}:")
#         print(", ".join([feature_names[i] for i in topic.argsort()[:-num_top_words - 1:-1]]))

# display_topics(lda_model, feature_names)

# # ----------------------------
# # 5️⃣ Topic Distribution Bar Chart
# # ----------------------------
# topic_distribution = lda_model.transform(dtm).argmax(axis=1)
# topic_counts = pd.Series(topic_distribution).value_counts().sort_index()

# plt.figure(figsize=(10, 6))
# plt.bar(topic_counts.index.astype(str), topic_counts.values, color='skyblue')
# plt.title("Topic Frequency Distribution (LDA)")
# plt.xlabel("Topic ID")
# plt.ylabel("Number of Documents")
# plt.tight_layout()
# plt.savefig("lda_topic_frequency.png")
# # plt.show() # Uncomment if running in a notebook

# # ----------------------------
# # 6️⃣ Interactive pyLDAvis Visualization (HTML)
# # ----------------------------
# print("\n⚙️ Preparing pyLDAvis visualization...")

# try:
#     # Use the updated .lda_model.prepare for Scikit-Learn LDA objects
#     lda_vis = pyLDAvis.lda_model.prepare(
#         lda_model, 
#         dtm, 
#         vectorizer, 
#         mds="tsne"
#     )

#     pyLDAvis.save_html(lda_vis, "lda_visualization.html")
#     print("✅ Saved interactive LDA visualization as 'lda_visualization.html'")
# except Exception as e:
#     print(f"❌ pyLDAvis error: {e}")

# print("🎯 All visualizations exported successfully.")

















import os
import re
import nltk
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

from nltk.corpus import stopwords
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.metrics.pairwise import cosine_similarity

# ----------------------------
# 0️⃣ Stopwords
# ----------------------------
nltk.download("stopwords")
stop_words = set(stopwords.words("english"))

custom_stopwords = {
    "description", "link", "links", "http", "https", "www", 
    "title", "date", "summary", "read", "more", "said", "also"
}
stop_words = stop_words.union(custom_stopwords)

# ----------------------------
# 1️⃣ Load & Clean Data
# ----------------------------
BASE_DIR = "news_outlet"
FILES = ["DTE_climate_news_live.txt"]

def load_articles():
    texts = []
    for file in FILES:
        path = os.path.join(BASE_DIR, file)
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                articles = re.split(r"\n\s*\n", f.read().strip())
                texts.extend(articles)
    return [t.strip() for t in texts if len(t.strip()) > 50]

def clean_text(text):
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    text = text.lower().strip()
    return " ".join(w for w in text.split() if w not in stop_words)

raw_docs = load_articles()
docs = [clean_text(doc) for doc in raw_docs]

print(f"✅ Loaded {len(docs)} articles.")

# ----------------------------
# 2️⃣ Vectorization
# ----------------------------
vectorizer = CountVectorizer(
    max_df=0.95,
    min_df=2,
    stop_words=list(stop_words)
)

dtm = vectorizer.fit_transform(docs)

# ----------------------------
# 3️⃣ Fit LDA
# ----------------------------
num_topics = 8

lda_model = LatentDirichletAllocation(
    n_components=num_topics,
    random_state=42,
    learning_method="batch"
)

lda_model.fit(dtm)

# ----------------------------
# 4️⃣ LDA PERFORMANCE METRICS
# ----------------------------
print("\n📊 LDA Model Performance Metrics")

# 1. Perplexity (lower is better)
perplexity = lda_model.perplexity(dtm)
print(f"🔹 Perplexity: {perplexity:.2f}")

# 2. Log Likelihood
log_likelihood = lda_model.score(dtm)
print(f"🔹 Log Likelihood: {log_likelihood:.2f}")

# 3. Topic–Term Sparsity
topic_term_sparsity = np.mean(lda_model.components_ == 0)
print(f"🔹 Topic-Term Sparsity: {topic_term_sparsity:.4f}")

# 4. Document–Topic Sparsity
doc_topic_dist = lda_model.transform(dtm)
doc_topic_sparsity = np.mean(doc_topic_dist < 0.01)
print(f"🔹 Document-Topic Sparsity: {doc_topic_sparsity:.4f}")

# 5. Topic Coherence (cosine similarity)
def lda_topic_coherence(model, dtm, top_n=10):
    coherences = []
    for topic in model.components_:
        top_indices = topic.argsort()[-top_n:]
        vectors = dtm[:, top_indices].T
        sim = cosine_similarity(vectors)
        coherences.append(sim[np.triu_indices_from(sim, k=1)].mean())
    return np.mean(coherences)

coherence = lda_topic_coherence(lda_model, dtm)
print(f"🔹 Average Topic Coherence (cosine): {coherence:.4f}")

print("🎯 LDA evaluation complete.")
