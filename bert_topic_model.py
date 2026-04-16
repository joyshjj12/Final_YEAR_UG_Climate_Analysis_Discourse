# import os
# import re
# import numpy as np
# import pandas as pd
# from bertopic import BERTopic
# from gensim.corpora.dictionary import Dictionary
# from gensim.models.coherencemodel import CoherenceModel

# BASE_DIR = "news_outlet"
# FILES = ["DTE_climate_news.txt", "IE_climate_news.txt", "IT_climate_news.txt"]

# def load_articles():
#     texts = []
#     for file in FILES:
#         path = os.path.join(BASE_DIR, file)
#         with open(path, "r", encoding="utf-8") as f:
#             content = f.read()
#             articles = re.split(r"\n\s*\n", content.strip())  # split headline + desc
#             texts.extend(articles)
#     return [t.strip() for t in texts if len(t.strip()) > 50]

# def clean_text(text):
#     text = re.sub(r"http\S+", "", text)  # remove URLs
#     text = re.sub(r"[^a-zA-Z\s]", "", text)
#     return text.lower().strip()

# if __name__ == "__main__":
#     texts = [clean_text(t) for t in load_articles()]
#     print(f"✅ Loaded {len(texts)} cleaned articles for evaluation.\n")

#     # -------------------------
#     # LOAD BERTopic MODEL
#     # -------------------------
#     topic_model = BERTopic.load("bertopic_model")

#     # -------------------------
#     # TOPIC METRICS CALCULATION
#     # -------------------------
#     topics = topic_model.get_topics()
#     topic_words = [[word for word, _ in topic_model.get_topic(topic)] for topic in topics.keys() if topic != -1]

#     # Tokenize text for coherence evaluation
#     tokenized_docs = [t.split() for t in texts]

#     # Build Gensim dictionary
#     dictionary = Dictionary(tokenized_docs)
#     corpus = [dictionary.doc2bow(text) for text in tokenized_docs]

#     # --- Coherence (C_V and C_NPMI) ---
#     print("🔍 Computing topic coherence... this may take a few minutes.")
#     coherence_model_cv = CoherenceModel(
#         topics=topic_words, texts=tokenized_docs, dictionary=dictionary, coherence='c_v', processes=1
#     )
#     coherence_cv = coherence_model_cv.get_coherence()

#     coherence_model_npmi = CoherenceModel(
#         topics=topic_words, texts=tokenized_docs, dictionary=dictionary, coherence='c_npmi', processes=1
#     )
#     coherence_npmi = coherence_model_npmi.get_coherence()

#     # --- Topic Diversity ---
#     unique_words = set([word for topic in topic_words for word in topic])
#     topic_diversity = len(unique_words) / (len(topic_words) * len(topic_words[0]))

#     # --- Document Distribution ---
#     df = topic_model.get_document_info(texts)
#     topic_counts = df["Topic"].value_counts(normalize=True) * 100

#     # -------------------------
#     # DISPLAY RESULTS
#     # -------------------------
#     print("\n========== TOPIC MODEL PERFORMANCE ==========\n")
#     print(f"🧩 Topic Coherence (C_V):     {coherence_cv:.4f}")
#     print(f"🧠 Topic Coherence (C_NPMI):  {coherence_npmi:.4f}")
#     print(f"🌈 Topic Diversity:           {topic_diversity:.4f}")
#     print("\n📊 Document Distribution (%):")
#     print(topic_counts.sort_index())

#     # Save results
#     results = {
#         "Coherence_CV": [coherence_cv],
#         "Coherence_NPMI": [coherence_npmi],
#         "Topic_Diversity": [topic_diversity]
#     }
#     pd.DataFrame(results).to_csv("bertopic_metrics.csv", index=False)
#     print("\n✅ Metrics saved to bertopic_metrics.csv")












import os
import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
from sklearn.preprocessing import LabelEncoder, StandardScaler

# --- 1. DATA-DRIVEN FEATURE ENGINEERING ---
def get_custom_features(texts):
    # These were discovered via your TF-IDF keyword analysis
    action_words = ['cop30', 'finance', 'transition', 'adaptation', 'nations', 
                    'fossil', 'carbon', 'conference', 'policy', 'agreement', 'global']
    
    info_words = ['heat', 'tracker', 'temperature', 'highest', 'record', 
                  'cities', 'maximum', 'jump', 'recorded', 'normal', 'daily']
    
    features = []
    for text in texts:
        t = str(text).lower()
        act_count = sum(t.count(w) for w in action_words)
        info_count = sum(t.count(w) for w in info_words)
        length = len(t.split())
        features.append([act_count, info_count, length])
    return np.array(features)

def main():
    # --- 2. DATA LOADING & PREPARATION ---
    file_path = r'C:\final_year_project\climate_action_full_analysis.csv'
    
    if not os.path.exists(file_path):
        print(f"Error: File not found at {file_path}")
        return

    df = pd.read_csv(file_path, encoding='cp1252').dropna(subset=['title', 'description', 'Action_Type'])
    df["full_text"] = df["title"] + " " + df["description"]
    
    le = LabelEncoder()
    y = le.fit_transform(df["Action_Type"])
    
    # --- 3. EMBEDDING GENERATION ---
    print("Step 1: Generating Sentence-BERT Embeddings...")
    sbert_model = SentenceTransformer("all-MiniLM-L6-v2")
    X_embeddings = sbert_model.encode(df["full_text"].tolist(), show_progress_bar=True)
    
    print("Step 2: Applying Data-Driven Keyword features...")
    X_custom = get_custom_features(df["full_text"])
    
    X_final = np.hstack((X_embeddings, X_custom))

    # --- 4. TRAIN/TEST SPLIT ---
    X_train, X_test, y_train, y_test = train_test_split(
        X_final, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # --- 5. SCALING & MODEL TRAINING ---
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    classifier = SVC(C=10, kernel='rbf', gamma='scale', class_weight='balanced', probability=True)
    
    print("Step 3: Training the Optimized SVM...")
    classifier.fit(X_train_scaled, y_train)
    
    # --- 6. ENHANCED EVALUATION (THRESHOLD TUNING) ---
    # Instead of default .predict(), we use probabilities to lower the bar for 'Actionable'
    probs_test = classifier.predict_proba(X_test_scaled)
    
    # We lower threshold for 'Actionable' (Class 0) from 0.50 to 0.40
    # This captures more 'Actionable' items that the model was previously 'unsure' about.
    custom_threshold = 0.40
    y_pred_tuned = [0 if p[0] > custom_threshold else 1 for p in probs_test]

    print("\n" + "="*45)
    print(f"FINAL EVALUATION (Threshold Tuned to {custom_threshold})")
    print("="*45)
    print(f"Overall Accuracy: {accuracy_score(y_test, y_pred_tuned):.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred_tuned, target_names=le.classes_))

    # --- 7. REAL-TIME PREDICTION DEMO ---
    print("\n" + "="*45)
    print("PREDICTING NEW HEADLINES (Action-Sensitive)")
    print("="*45)
    
    demo_headlines = [
        "COP30 summit concludes with a global finance agreement for transition nations.",
        "Daily heat tracker shows temperature jump in several cities reaching record levels.",
        "New fossil fuel tax policies signed by world leaders today.",
        "Maximum recorded rainfall causing flash floods in urban centers."
    ]

    demo_embeddings = sbert_model.encode(demo_headlines)
    demo_custom = get_custom_features(demo_headlines)
    demo_combined = np.hstack((demo_embeddings, demo_custom))
    demo_scaled = scaler.transform(demo_combined)
    
    demo_probs = classifier.predict_proba(demo_scaled)

    for i, text in enumerate(demo_headlines):
        # Use the same custom threshold for prediction
        label_idx = 0 if demo_probs[i][0] > custom_threshold else 1
        label = le.classes_[label_idx]
        confidence = demo_probs[i][label_idx] * 100
        
        print(f"News: {text}")
        print(f"Prediction: {label} ({confidence:.2f}% confidence)")
        print("-" * 30)

if __name__ == "__main__":
    main()