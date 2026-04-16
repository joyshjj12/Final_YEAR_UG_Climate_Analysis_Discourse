# # ======================================
# # NMF Full Visualization Report (HTML Export)
# # Compatible with pyLDAvis >= 4.x
# # ======================================

# import os
# import re
# import nltk
# import matplotlib.pyplot as plt
# import pandas as pd
# import numpy as np

# from nltk.corpus import stopwords
# from sklearn.feature_extraction.text import TfidfVectorizer
# from sklearn.decomposition import NMF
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
# FILES = ["DTE_climate_news_live.txt", "IE_climate_news.txt", "IT_climate_news.txt"]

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
# # 2️⃣ TF-IDF Vectorization
# # ----------------------------
# vectorizer = TfidfVectorizer(
#     max_df=0.95,
#     min_df=2,
#     stop_words="english"
# )
# dtm = vectorizer.fit_transform(docs)

# # ----------------------------
# # 3️⃣ Fit NMF Model
# # ----------------------------
# num_topics = 8  # Tune this based on coherence or visual fit
# nmf_model = NMF(
#     n_components=num_topics,
#     random_state=42,
#     init="nndsvda",
#     max_iter=400
# )
# nmf_model.fit(dtm)

# # ----------------------------
# # 4️⃣ Display Top Words per Topic
# # ----------------------------
# def display_topics(model, feature_names, num_top_words=10):
#     for topic_idx, topic in enumerate(model.components_):
#         print(f"\n🧩 Topic {topic_idx}:")
#         print(", ".join([feature_names[i] for i in topic.argsort()[:-num_top_words - 1:-1]]))

# feature_names = vectorizer.get_feature_names_out()
# display_topics(nmf_model, feature_names)

# # ----------------------------
# # 5️⃣ Topic Distribution Bar Chart
# # ----------------------------
# topic_distribution = nmf_model.transform(dtm).argmax(axis=1)
# topic_counts = pd.Series(topic_distribution).value_counts().sort_index()

# plt.figure(figsize=(10,6))
# plt.bar(topic_counts.index.astype(str), topic_counts.values, color="lightcoral")
# plt.title("Topic Frequency Distribution (NMF)")
# plt.xlabel("Topic ID")
# plt.ylabel("Number of Documents")
# plt.tight_layout()
# plt.savefig("nmf_topic_frequency.png")
# plt.show()

# # ----------------------------
# # 6️⃣ Interactive pyLDAvis Visualization (HTML)
# # ----------------------------
# print("⚙️ Preparing pyLDAvis visualization (modern version)...")

# # Compute components required by pyLDAvis
# topic_term_dists = nmf_model.components_ / nmf_model.components_.sum(axis=1)[:, np.newaxis]
# doc_topic_dists = nmf_model.transform(dtm)
# doc_topic_dists = doc_topic_dists / doc_topic_dists.sum(axis=1)[:, np.newaxis]
# doc_lengths = np.array(dtm.sum(axis=1)).flatten()
# vocab = vectorizer.get_feature_names_out()
# term_frequency = np.array(dtm.sum(axis=0)).flatten()

# # Prepare visualization
# nmf_vis = pyLDAvis.prepare(
#     topic_term_dists=topic_term_dists,
#     doc_topic_dists=doc_topic_dists,
#     doc_lengths=doc_lengths,
#     vocab=vocab,
#     term_frequency=term_frequency
# )

# pyLDAvis.save_html(nmf_vis, "nmf_visualization.html")
# print("✅ Saved interactive NMF visualization as 'nmf_visualization.html'")

# print("🎯 All visualizations exported successfully.")














import os
import re
# import nltk
# import matplotlib.pyplot as plt
# import pandas as pd
# import numpy as np

# from nltk.corpus import stopwords
# from sklearn.feature_extraction.text import TfidfVectorizer
# from sklearn.decomposition import NMF
# import pyLDAvis
# from pyLDAvis import prepare

# # ----------------------------
# # 0️⃣ Setup & Indian News Stopwords
# # ----------------------------
# nltk.download("stopwords")
# stop_words = set(stopwords.words("english"))

# # Cleaning city names and web-junk based on your previous output
# indian_cities = {"srinagar", "delhi", "patna", "guwahati", "hisar", "chennai", "dehradun", "itanagar", "kohima", "thiruvananthapuram", "india"}
# web_junk = {"content", "click", "tracker", "daily", "minimum", "maximum", "respectively", "stay", "degrees", "sees", "link", "read", "more"}
# stop_words.update(indian_cities)
# stop_words.update(web_junk)

# # ----------------------------
# # 1️⃣ Load & Filter Data (The Fix)
# # ----------------------------
# BASE_DIR = "news_outlet"
# FILES = ["DTE_climate_news_live.txt"]

# def load_articles():
#     texts = []
#     for file in FILES:
#         path = os.path.join(BASE_DIR, file)
#         if os.path.exists(path):
#             with open(path, "r", encoding="utf-8") as f:
#                 content = f.read()
#                 articles = re.split(r"\n\s*\n", content.strip())
#                 texts.extend(articles)
#     return [t.strip() for t in texts if len(t.strip()) > 50]

# def clean_text(text):
#     text = re.sub(r"http\S+", "", text)
#     text = re.sub(r"[^a-zA-Z\s]", "", text)
#     text = text.lower().strip()
#     words = [word for word in text.split() if word not in stop_words]
#     return " ".join(words)

# raw_docs = load_articles()
# # CRITICAL FIX: Only keep documents that actually have words after cleaning
# docs = [clean_text(doc) for doc in raw_docs]
# docs = [d for d in docs if len(d.split()) > 5] 

# print(f"✅ Loaded and filtered to {len(docs)} quality articles.")

# # ----------------------------
# # 2️⃣ Vectorization & Modeling
# # ----------------------------
# vectorizer = TfidfVectorizer(max_df=0.90, min_df=3, stop_words="english")
# dtm = vectorizer.fit_transform(docs)

# num_topics = 8
# nmf_model = NMF(n_components=num_topics, random_state=42, init="nndsvda", max_iter=800)
# W = nmf_model.fit_transform(dtm) 
# H = nmf_model.components_        

# # ----------------------------
# # 3️⃣ Safe Visualization (Manual Normalization)
# # ----------------------------
# print("\n⚙️ Preparing pyLDAvis visualization...")

# def safe_norm(probs):
#     row_sums = probs.sum(axis=1)
#     # Replaces 0 with a very small number to allow division
#     return probs / (row_sums[:, np.newaxis] + 1e-10)

# try:
#     topic_term_dists = safe_norm(H)
#     doc_topic_dists = safe_norm(W)
#     doc_lengths = np.array(dtm.sum(axis=1)).flatten()
#     term_freqs = np.array(dtm.sum(axis=0)).flatten()
#     vocab = vectorizer.get_feature_names_out()

#     # Removed 'validate' parameter for compatibility with pyLDAvis 2.x
#     vis_data = prepare(
#         topic_term_dists=topic_term_dists,
#         doc_topic_dists=doc_topic_dists,
#         doc_lengths=doc_lengths,
#         vocab=vocab,
#         term_frequency=term_freqs,
#         sort_topics=False
#     )

#     pyLDAvis.save_html(vis_data, "nmf_visualization.html")
#     print("✅ Successfully saved 'nmf_visualization.html'!")

# except Exception as e:
#     print(f"❌ Visualization Error: {e}")

# print("🎯 Done.")




















# import os
# import re
# import nltk
# import matplotlib.pyplot as plt
# import pandas as pd
# import numpy as np

# from nltk.corpus import stopwords
# from sklearn.feature_extraction.text import TfidfVectorizer
# from sklearn.decomposition import NMF
# import pyLDAvis
# from pyLDAvis import prepare

# # ----------------------------
# # 0️⃣ Setup & Indian News Stopwords
# # ----------------------------
# nltk.download("stopwords")
# stop_words = set(stopwords.words("english"))

# # Added "summary" and "description" since they appear in your text format
# custom_junk = {
#     "srinagar", "delhi", "patna", "guwahati", "hisar", "chennai", "dehradun", 
#     "itanagar", "kohima", "thiruvananthapuram", "india", "content", "click", 
#     "tracker", "daily", "minimum", "maximum", "respectively", "stay", 
#     "degrees", "sees", "link", "read", "more", "summary", "description", "found"
# }
# stop_words.update(custom_junk)

# # ----------------------------
# # 1️⃣ Load & Filter Data
# # ----------------------------
# BASE_DIR = "news_outlet"
# FILES = ["DTE_climate_news_live.txt", "IE_climate_news.txt", "IT_climate_news.txt"]

# def load_articles():
#     texts = []
#     for file in FILES:
#         path = os.path.join(BASE_DIR, file)
#         if os.path.exists(path):
#             with open(path, "r", encoding="utf-8") as f:
#                 content = f.read()
#                 # Split by the equals sign divider often found in these scraped files
#                 articles = re.split(r"={10,}", content)
#                 texts.extend(articles)
#     return [t.strip() for t in texts if len(t.strip()) > 50]

# def clean_text(text):
#     # Remove metadata labels like "TITLE:", "DATE:", "LINK:"
#     text = re.sub(r"(TITLE|DATE|DESCRIPTION|LINK):", "", text)
#     text = re.sub(r"http\S+", "", text)
#     text = re.sub(r"[^a-zA-Z\s]", "", text)
#     text = text.lower().strip()
#     words = [word for word in text.split() if word not in stop_words]
#     return " ".join(words)

# raw_docs = load_articles()
# docs = [clean_text(doc) for doc in raw_docs]
# # Only keep docs with at least 10 meaningful words
# docs = [d for d in docs if len(d.split()) > 10] 

# print(f"✅ Filtered to {len(docs)} quality articles.")

# # ----------------------------
# # 2️⃣ Vectorization & Modeling
# # ----------------------------
# vectorizer = TfidfVectorizer(max_df=0.85, min_df=2, stop_words="english")
# dtm = vectorizer.fit_transform(docs)

# nmf_model = NMF(n_components=8, random_state=42, init="nndsvda", max_iter=1000)
# W = nmf_model.fit_transform(dtm) 
# H = nmf_model.components_        

# # ----------------------------
# # 3️⃣ The "Bulletproof" Normalization
# # ----------------------------
# print("\n⚙️ Preparing pyLDAvis visualization...")

# def bulletproof_norm(probs):
#     """Force rows to sum to 1, even if they are all zeros."""
#     row_sums = probs.sum(axis=1)
#     # If a row is all zeros, give it a tiny uniform distribution so it sums to 1
#     probs[row_sums == 0] = 1.0 / probs.shape[1]
#     # Re-calculate sums and divide
#     new_sums = probs.sum(axis=1)
#     return probs / new_sums[:, np.newaxis]

# try:
#     topic_term_dists = bulletproof_norm(H)
#     doc_topic_dists = bulletproof_norm(W)
    
#     doc_lengths = np.array(dtm.sum(axis=1)).flatten()
#     term_freqs = np.array(dtm.sum(axis=0)).flatten()
#     vocab = vectorizer.get_feature_names_out()

#     vis_data = prepare(
#         topic_term_dists=topic_term_dists,
#         doc_topic_dists=doc_topic_dists,
#         doc_lengths=doc_lengths,
#         vocab=vocab,
#         term_frequency=term_freqs,
#         sort_topics=False
#     )

#     # pyLDAvis.save_html(vis_data, "nmf_visualization.html")
#     # print("✅ Successfully saved 'nmf_visualization.html'!")

# except Exception as e:
#     print(f"❌ Visualization Error: {e}")

# print("🎯 Done.")



















import os
import re
import nltk
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import NMF
from sklearn.metrics.pairwise import cosine_similarity

import pyLDAvis
from pyLDAvis import prepare

# ----------------------------
# 0️⃣ Setup & Stopwords
# ----------------------------
nltk.download("stopwords")
stop_words = set(stopwords.words("english"))

custom_junk = {
    "srinagar", "delhi", "patna", "guwahati", "hisar", "chennai", "dehradun", 
    "itanagar", "kohima", "thiruvananthapuram", "india", "content", "click", 
    "tracker", "daily", "minimum", "maximum", "respectively", "stay", 
    "degrees", "sees", "link", "read", "more", "summary", "description", "found"
}
stop_words.update(custom_junk)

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
                content = f.read()
                articles = re.split(r"={10,}", content)
                texts.extend(articles)
    return [t.strip() for t in texts if len(t.strip()) > 50]

def clean_text(text):
    text = re.sub(r"(TITLE|DATE|DESCRIPTION|LINK):", "", text)
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    text = text.lower().strip()
    words = [word for word in text.split() if word not in stop_words]
    return " ".join(words)

raw_docs = load_articles()
docs = [clean_text(doc) for doc in raw_docs]
docs = [d for d in docs if len(d.split()) > 10]

print(f"✅ Filtered to {len(docs)} quality articles.")

# ----------------------------
# 2️⃣ TF-IDF + NMF
# ----------------------------
vectorizer = TfidfVectorizer(max_df=0.85, min_df=2, stop_words="english")
dtm = vectorizer.fit_transform(docs)

nmf_model = NMF(
    n_components=8,
    random_state=42,
    init="nndsvda",
    max_iter=1000
)

W = nmf_model.fit_transform(dtm)  # doc-topic
H = nmf_model.components_         # topic-term

# ----------------------------
# 3️⃣ 🔍 NMF PERFORMANCE METRICS
# ----------------------------
print("\n📊 NMF Model Performance Metrics")

# 1. Reconstruction Error
reconstruction_error = nmf_model.reconstruction_err_
print(f"🔹 Reconstruction Error: {reconstruction_error:.4f}")

# 2. Topic Sparsity (higher = more interpretable)
topic_sparsity = np.mean(H == 0)
print(f"🔹 Topic-Term Sparsity: {topic_sparsity:.4f}")

# 3. Document-Topic Sparsity
doc_sparsity = np.mean(W == 0)
print(f"🔹 Document-Topic Sparsity: {doc_sparsity:.4f}")

# 4. Topic Coherence (cosine similarity among top terms)
def topic_coherence(H, top_n=10):
    coherences = []
    for topic in H:
        top_indices = topic.argsort()[-top_n:]
        vectors = dtm[:, top_indices].T
        sim = cosine_similarity(vectors)
        coherences.append(sim[np.triu_indices_from(sim, k=1)].mean())
    return np.mean(coherences)

coherence_score = topic_coherence(H)
print(f"🔹 Average Topic Coherence (cosine): {coherence_score:.4f}")

# ----------------------------
# 4️⃣ pyLDAvis (unchanged logic)
# ----------------------------
print("\n⚙️ Preparing pyLDAvis visualization...")

def bulletproof_norm(probs):
    row_sums = probs.sum(axis=1)
    probs[row_sums == 0] = 1.0 / probs.shape[1]
    return probs / probs.sum(axis=1)[:, np.newaxis]

try:
    topic_term_dists = bulletproof_norm(H)
    doc_topic_dists = bulletproof_norm(W)
    
    doc_lengths = np.array(dtm.sum(axis=1)).flatten()
    term_freqs = np.array(dtm.sum(axis=0)).flatten()
    vocab = vectorizer.get_feature_names_out()

    vis_data = prepare(
        topic_term_dists=topic_term_dists,
        doc_topic_dists=doc_topic_dists,
        doc_lengths=doc_lengths,
        vocab=vocab,
        term_frequency=term_freqs,
        sort_topics=False
    )

except Exception as e:
    print(f"❌ Visualization Error: {e}")

print("🎯 Done.")
