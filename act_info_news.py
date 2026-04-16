# 


























# import pandas as pd
# import matplotlib.pyplot as plt

# # 1. Load your dataset
# file_path = r'C:\final_year_project\climate_action_full_analysis.csv'
# df = pd.read_csv(file_path)

# # 2. Data Cleaning: Convert 'date' to actual datetime objects
# # 'errors=coerce' fixes the "No Date Found" error by making it NaT (Not a Time)
# df['date'] = pd.to_datetime(df['date'], errors='coerce')

# # 3. Remove rows with missing dates so they don't break the timeline
# df = df.dropna(subset=['date'])

# # 4. Sort by date to ensure the timeline is linear
# df = df.sort_values('date')

# # 5. Chronological Split (Median Split)
# # Dividing the cleaned data into two equal halves
# mid_index = len(df) // 2
# period_1 = df.iloc[:mid_index]
# period_2 = df.iloc[mid_index:]

# # 6. Calculate Metrics for both periods
# def get_stats(data_subset):
#     return data_subset['Action_Type'].value_counts(normalize=True) * 100

# stats_1 = get_stats(period_1)
# stats_2 = get_stats(period_2)

# # --- RESULTS OUTPUT ---
# print(f"--- Final Year Project: Temporal Analysis ---")
# print(f"Total Valid Articles: {len(df)}\n")

# p1_start, p1_end = period_1['date'].min().date(), period_1['date'].max().date()
# print(f"PERIOD 1 ({p1_start} to {p1_end}):")
# print(f"  Informational: {stats_1.get('Informational (Reporting/Facts)', 0):.2f}%")
# print(f"  Actionable:    {stats_1.get('Actionable (Policy/Advice/Action)', 0):.2f}%")

# p2_start, p2_end = period_2['date'].min().date(), period_2['date'].max().date()
# print(f"\nPERIOD 2 ({p2_start} to {p2_end}):")
# print(f"  Informational: {stats_2.get('Informational (Reporting/Facts)', 0):.2f}%")
# print(f"  Actionable:    {stats_2.get('Actionable (Policy/Advice/Action)', 0):.2f}%\n")

# # 7. Visualization for WPS Word
# labels = ['Informational', 'Actionable']
# p1_vals = [stats_1.get('Informational (Reporting/Facts)', 0), stats_1.get('Actionable (Policy/Advice/Action)', 0)]
# p2_vals = [stats_2.get('Informational (Reporting/Facts)', 0), stats_2.get('Actionable (Policy/Advice/Action)', 0)]

# x = [0, 1]
# width = 0.35

# fig, ax = plt.subplots(figsize=(10, 6))
# ax.bar([i - width/2 for i in x], p1_vals, width, label='Early Period', color='#3498db')
# ax.bar([i + width/2 for i in x], p2_vals, width, label='Recent Period', color='#2ecc71')

# ax.set_ylabel('Percentage (%)')
# ax.set_title('Shift in Climate News Framing (2025-2026)')
# ax.set_xticks(x)
# ax.set_xticklabels(labels)
# ax.legend()

# plt.tight_layout()
# plt.show()

































# import os
# import pandas as pd
# from bertopic import BERTopic
# from bertopic.representation import KeyBERTInspired
# from sklearn.feature_extraction.text import CountVectorizer, ENGLISH_STOP_WORDS
# from umap import UMAP

# # 1. CLEAN ENVIRONMENT
# os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3' 
# os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

# # 2. LOAD AND CLEAN DATA
# file_path = r'C:\final_year_project\climate_action_full_analysis.csv'
# df = pd.read_csv(file_path, encoding='cp1252')

# df['date'] = pd.to_datetime(df['date'], dayfirst=True, errors='coerce')
# df = df.dropna(subset=['date', 'title', 'description']).reset_index(drop=True)

# docs = (df['title'].fillna('') + " " + df['description'].fillna('')).tolist()
# label_map = {label: i for i, label in enumerate(df['Action_Type'].unique())}
# y_labels = df['Action_Type'].map(label_map).values
# timestamps = df['date'].tolist()

# # 3. CONFIGURE MODEL COMPONENTS (WITH CUSTOM STOPWORDS)
# # Define your extra "junk" words here
# my_custom_stopwords = ["title", "description", "2026", "2025", "content", "found"]

# # Merge standard English words with your custom list
# all_stopwords = ENGLISH_STOP_WORDS.union(my_custom_stopwords)

# umap_model = UMAP(n_neighbors=15, n_components=5, min_dist=0.0, metric='cosine', random_state=42)

# # Apply the merged stopword list here
# vectorizer_model = CountVectorizer(
#     stop_words=list(all_stopwords), 
#     ngram_range=(1, 2)
# )

# representation_model = KeyBERTInspired()

# topic_model = BERTopic(
#     umap_model=umap_model,
#     vectorizer_model=vectorizer_model,
#     representation_model=representation_model,
#     calculate_probabilities=True,
#     verbose=True
# )

# # 4. TRAIN
# topics, probs = topic_model.fit_transform(docs, y=y_labels)

# # 5. DYNAMIC & CLASS ANALYSIS
# topics_over_time = topic_model.topics_over_time(docs, timestamps)
# topics_per_class = topic_model.topics_per_class(docs, classes=df['Action_Type'])

# # 6. REFINEMENT
# new_topics = topic_model.reduce_outliers(docs, topics, strategy="probabilities", probabilities=probs)
# topic_model.update_topics(docs, topics=new_topics)

# # 7. SAVE EVERYTHING
# df['Specific_Topic_ID'] = new_topics
# df['Topic_Name'] = [topic_model.get_topic_info(t)['Name'].values[0] for t in new_topics]
# df.to_csv(r'C:\final_year_project\final_supervised_analysis.csv', index=False)

# topic_model.save("climate_model_2026", serialization="safetensors", save_ctfidf=True)

# print("\n--- Training Complete with Custom Stopwords! ---")

# import os
# import pandas as pd
# from bertopic import BERTopic

# # 1. CLEAN ENVIRONMENT
# os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3' 

# # 2. LOAD THE TRAINED MODEL
# # This loads the 'map' you already built. No training happens here!
# loaded_model = BERTopic.load("climate_model_2026")

# # 3. NEW DATA TO PREDICT
# # You can add any new climate-related sentences here
# new_articles = [
#     "Heavy rainfall in Kerala leads to massive urban flooding and infrastructure damage.",
#     "International summit concludes with new carbon tax agreements for 2027.",
#     "Researchers discover a new species of drought-resistant wheat in Rajasthan."
# ]

# # 4. RUN PREDICTION
# # We use .transform() instead of .fit_transform()
# topics, probs = loaded_model.transform(new_articles)

# # 5. SHOW RESULTS
# print("\n--- Model Prediction Results ---")
# for text, t_id in zip(new_articles, topics):
#     # Get the name of the topic from the loaded model
#     topic_name = loaded_model.get_topic_info(t_id)['Name'].values[0]
    
#     # If the model returns -1, it means the text is an 'outlier' (didn't fit)
#     if t_id == -1:
#         print(f"Article: {text[:50]}...\nResult: No matching topic found (Outlier)\n")
#     else:
#         print(f"Article: {text[:50]}...\nResult: Topic {t_id} ({topic_name})\n")































# import os
# import pandas as pd
# from bertopic import BERTopic
# from bertopic.representation import KeyBERTInspired
# from sklearn.feature_extraction.text import CountVectorizer, ENGLISH_STOP_WORDS
# from umap import UMAP

# # --- 1. ENVIRONMENT & DATA LOADING ---
# os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3' 
# file_path = r'C:\final_year_project\climate_action_full_analysis.csv'
# df = pd.read_csv(file_path, encoding='cp1252')

# # Clean dates and drop empty rows
# df['date'] = pd.to_datetime(df['date'], dayfirst=True, errors='coerce')
# df = df.dropna(subset=['date', 'title', 'description']).reset_index(drop=True)

# docs = (df['title'].fillna('') + " " + df['description'].fillna('')).tolist()
# timestamps = df['date'].tolist()
# y_labels = df['Action_Type'].map({label: i for i, label in enumerate(df['Action_Type'].unique())}).values

# # --- 2. THE "LIBRARIAN" (CONFIGURATION) ---
# # Your custom junk words
# my_custom_stopwords = ["title", "description", "2026", "2025", "content", "found"]
# all_stopwords = ENGLISH_STOP_WORDS.union(my_custom_stopwords)

# # Predictability Lock
# umap_model = UMAP(n_neighbors=15, n_components=5, min_dist=0.0, metric='cosine', random_state=42)
# vectorizer_model = CountVectorizer(stop_words=list(all_stopwords), ngram_range=(1, 2))
# representation_model = KeyBERTInspired()

# topic_model = BERTopic(
#     umap_model=umap_model,
#     vectorizer_model=vectorizer_model,
#     representation_model=representation_model,
#     calculate_probabilities=True,
#     verbose=True
# )

# # --- 3. THE TRAINING PHASE ---
# print("Training the Climate Model...")
# topics, probs = topic_model.fit_transform(docs, y=y_labels)

# # Refine Outliers (Fixes the 'Topic -1' issue)
# new_topics = topic_model.reduce_outliers(docs, topics, strategy="probabilities", probabilities=probs)
# topic_model.update_topics(docs, topics=new_topics)

# # Save the polished model
# topic_model.save("climate_model_2026", serialization="safetensors", save_ctfidf=True)

# # --- 4. THE PREDICTION PHASE (TESTING) ---
# print("\n--- Running Predictions on New News ---")
# new_articles = [
#     "Heavy rainfall in Kerala leads to massive urban flooding and infrastructure damage.",
#     "International summit concludes with new carbon tax agreements for 2027.",
#     "Researchers discover a new species of drought-resistant wheat in Rajasthan."
# ]


# new_topics = topic_model.reduce_outliers(docs, topics, strategy="probabilities", probabilities=probs)

# # Force the model to use the custom stopwords again during the update
# topic_model.update_topics(docs, topics=new_topics, vectorizer_model=vectorizer_model)
# # Use the model we just trained
# predicted_topics, _ = topic_model.transform(new_articles)

# for text, t_id in zip(new_articles, predicted_topics):
#     topic_name = topic_model.get_topic_info(t_id)['Name'].values[0]
#     print(f"News: {text[:50]}... \nCategory: Topic {t_id} ({topic_name})\n")

# print("All done! Model saved and verified.")

# from gensim.models.coherencemodel import CoherenceModel
# import gensim.corpora as corpora
# from sklearn.metrics import classification_report

# # --- 5. CALCULATE PERFORMANCE METRICS ---
# print("\n--- Calculating Performance Metrics ---")

# # Fix: Manually extract topic words instead of using get_topics_lists()
# all_topics = topic_model.get_topics()
# # Filter out outlier topic (-1) if it exists
# topic_words = [
#     [word for word, _ in all_topics[topic]] 
#     for topic in all_topics if topic != -1
# ]

# # A. Topic Coherence
# documents = pd.DataFrame({"Document": docs, "ID": range(len(docs)), "Topic": new_topics})
# documents_per_topic = documents.groupby(['Topic'], as_index=False).agg({'Document': ' '.join})
# cleaned_docs = [doc.split() for doc in documents_per_topic.Document]
# id2word = corpora.Dictionary(cleaned_docs)

# # Pass our manually created 'topic_words' list here
# coherence_model = CoherenceModel(
#     topics=topic_words, 
#     texts=cleaned_docs, 
#     dictionary=id2word, 
#     coherence='c_v'
# )

# print(f"Topic Coherence Score (c_v): {round(coherence_model.get_coherence(), 3)}")
# # B. Classification Report (How well did the supervised training work?)
# # Comparing the model's topics against your original 'Action_Type' labels
# print("\nSupervised Classification Report:")
# print(classification_report(y_labels, new_topics[:len(y_labels)], zero_division=0))



























# import os
# import pandas as pd
# import numpy as np
# from bertopic import BERTopic
# from bertopic.representation import KeyBERTInspired
# from sklearn.feature_extraction.text import CountVectorizer, ENGLISH_STOP_WORDS
# from umap import UMAP
# from gensim.models.coherencemodel import CoherenceModel
# import gensim.corpora as corpora
# from sklearn.metrics import classification_report

# def main():
#     # --- 1. ENVIRONMENT & DATA LOADING ---
#     os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3' 
#     file_path = r'C:\final_year_project\climate_action_full_analysis.csv'
    
#     if not os.path.exists(file_path):
#         print(f"Error: File not found at {file_path}")
#         return

#     df = pd.read_csv(file_path, encoding='cp1252')

#     # Clean dates and drop empty rows
#     df['date'] = pd.to_datetime(df['date'], dayfirst=True, errors='coerce')
#     df = df.dropna(subset=['date', 'title', 'description']).reset_index(drop=True)

#     # Combine text for the model to read
#     docs = (df['title'].fillna('') + " " + df['description'].fillna('')).tolist()

#     # Map your CSV Categories to Numbers
#     unique_categories = df['Action_Type'].unique().tolist()
#     category_to_id = {label: i for i, label in enumerate(unique_categories)}
#     y_labels = df['Action_Type'].map(category_to_id).values

#     # --- 2. CONFIGURATION ---
#     my_custom_stopwords = ["title", "description", "2026", "2025", "content", "found", "summary", "report", "new", "study"]
#     all_stopwords = ENGLISH_STOP_WORDS.union(my_custom_stopwords)

#     umap_model = UMAP(n_neighbors=15, n_components=5, min_dist=0.0, metric='cosine', random_state=42)
#     vectorizer_model = CountVectorizer(stop_words=list(all_stopwords), ngram_range=(1, 2))
#     representation_model = KeyBERTInspired()

#     topic_model = BERTopic(
#         umap_model=umap_model,
#         vectorizer_model=vectorizer_model,
#         representation_model=representation_model,
#         calculate_probabilities=True,
#         verbose=True
#     )

#     # --- 3. TRAINING ---
#     print("Training the Climate Model...")
#     topics, probs = topic_model.fit_transform(docs, y=y_labels)

#     # Refine Outliers
#     new_topics = topic_model.reduce_outliers(docs, topics, strategy="probabilities", probabilities=probs)
#     topic_model.update_topics(docs, topics=new_topics, vectorizer_model=vectorizer_model)

#     # Save the model
#     topic_model.save("climate_model_2026", serialization="safetensors", save_ctfidf=True)

#     # --- 4. PREDICTION ---
#     print("\n--- Classifying New News ---")
#     new_articles = [
#         "Heavy rainfall in Kerala leads to massive urban flooding and infrastructure damage.",
#         "International summit concludes with new carbon tax agreements for 2027.",
#         "Researchers discover a new species of drought-resistant wheat in Rajasthan."
#     ]

#     predicted_topics, predicted_probs = topic_model.transform(new_articles)

#     for i, (text, t_id) in enumerate(zip(new_articles, predicted_topics)):
#         confidence = np.max(predicted_probs[i]) * 100
#         topic_keywords = topic_model.get_topic_info(t_id)['Name'].values[0]
#         print(f"News: {text[:70]}...")
#         print(f"Detected Keywords: {topic_keywords}")
#         print(f"Confidence: {confidence:.2f}%")
#         print("-" * 40)

#     # --- 5. PERFORMANCE METRICS ---
#     print("\n--- Final Quality Check ---")

#     all_topics = topic_model.get_topics()
#     topic_words = [[word for word, _ in all_topics[t]] for t in all_topics if t != -1]
    
#     documents = pd.DataFrame({"Document": docs, "Topic": new_topics})
#     documents_per_topic = documents.groupby(['Topic'], as_index=False).agg({'Document': ' '.join})
#     cleaned_docs = [doc.split() for doc in documents_per_topic.Document]
#     id2word = corpora.Dictionary(cleaned_docs)

#     coherence_model = CoherenceModel(
#         topics=topic_words, 
#         texts=cleaned_docs, 
#         dictionary=id2word, 
#         coherence='c_v',
#         processes=1 
#     )

#     print(f"Topic Coherence Score (c_v): {round(coherence_model.get_coherence(), 3)}")

#     print("\nSupervised Classification Report:")
#     print(classification_report(y_labels, new_topics, zero_division=0))

#     # --- 6. VISUALIZATION ---
#     print("\n--- Generating Graphs ---")
    
#     # We use topic_model directly here
#     fig_bar = topic_model.visualize_barchart(top_n_topics=8, n_words=10, height=300)
#     fig_bar.write_html("climate_word_importance.html")
    
#     fig_heatmap = topic_model.visualize_heatmap()
#     fig_heatmap.write_html("climate_topic_similarity.html")
    
#     fig_hierarchy = topic_model.visualize_hierarchy()
#     fig_hierarchy.write_html("climate_topic_hierarchy.html")
    
#     print("All graphs saved! Training and Analysis complete.")

# # --- THE SAFETY GUARD ---
# if __name__ == '__main__':
#     main()

































# import os
# import pandas as pd
# import numpy as np

# from sentence_transformers import SentenceTransformer
# from sklearn.svm import LinearSVC
# from sklearn.model_selection import train_test_split, GridSearchCV
# from sklearn.metrics import classification_report, accuracy_score
# from sklearn.preprocessing import LabelEncoder
# from sklearn.utils.class_weight import compute_class_weight
# from sklearn.calibration import CalibratedClassifierCV


# def main():

#     # ---------------------------------------------------
#     # 1. LOAD DATA
#     # ---------------------------------------------------
#     file_path = r'C:\final_year_project\climate_action_full_analysis.csv'

#     if not os.path.exists(file_path):
#         print(f"Error: File not found at {file_path}")
#         return

#     df = pd.read_csv(file_path, encoding='cp1252')

#     # Clean data
#     df['date'] = pd.to_datetime(df['date'], dayfirst=True, errors='coerce')
#     df = df.dropna(subset=['date', 'title', 'description', 'Action_Type']).reset_index(drop=True)

#     # Combine text
#     df["text"] = df["title"].fillna('') + " " + df["description"].fillna('')

#     # Encode labels
#     label_encoder = LabelEncoder()
#     y = label_encoder.fit_transform(df["Action_Type"])

#     # ---------------------------------------------------
#     # 2. TRAIN / TEST SPLIT
#     # ---------------------------------------------------
#     X_train, X_test, y_train, y_test = train_test_split(
#         df["text"],
#         y,
#         test_size=0.2,
#         random_state=42,
#         stratify=y
#     )

#     # ---------------------------------------------------
#     # 3. GENERATE BERT EMBEDDINGS
#     # ---------------------------------------------------
#     print("Generating BERT embeddings...")
#     embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

#     X_train_embeddings = embedding_model.encode(X_train.tolist(), show_progress_bar=True)
#     X_test_embeddings = embedding_model.encode(X_test.tolist(), show_progress_bar=True)

#     # ---------------------------------------------------
#     # 4. HANDLE CLASS IMBALANCE
#     # ---------------------------------------------------
#     class_weights = compute_class_weight(
#         class_weight="balanced",
#         classes=np.unique(y_train),
#         y=y_train
#     )

#     class_weight_dict = dict(enumerate(class_weights))

#     # ---------------------------------------------------
#     # 5. HYPERPARAMETER TUNING (GRID SEARCH)
#     # ---------------------------------------------------
#     print("Tuning SVM hyperparameters...")

#     param_grid = {
#         "C": [0.1, 0.5, 1, 2]
#     }

#     base_svm = LinearSVC(
#         class_weight=class_weight_dict,
#         max_iter=5000
#     )

#     grid = GridSearchCV(
#         base_svm,
#         param_grid,
#         cv=5,
#         scoring='f1_macro',
#         n_jobs=-1
#     )

#     grid.fit(X_train_embeddings, y_train)

#     print("Best C:", grid.best_params_["C"])
#     print("Best CV Macro-F1:", round(grid.best_score_, 3))

#     best_svm = grid.best_estimator_

#     # ---------------------------------------------------
#     # 6. CALIBRATE FOR PROBABILITY OUTPUT
#     # ---------------------------------------------------
#     print("Calibrating classifier for probability estimates...")
#     classifier = CalibratedClassifierCV(best_svm, cv=5)
#     classifier.fit(X_train_embeddings, y_train)

#     # ---------------------------------------------------
#     # 7. FINAL EVALUATION
#     # ---------------------------------------------------
#     print("\n--- FINAL MODEL EVALUATION ---")

#     y_pred = classifier.predict(X_test_embeddings)

#     accuracy = accuracy_score(y_test, y_pred)
#     print("Accuracy:", round(accuracy, 3))

#     print("\nClassification Report:")
#     print(classification_report(y_test, y_pred))

#     # ---------------------------------------------------
#     # 8. REAL-TIME PREDICTION
#     # ---------------------------------------------------
#     print("\n--- Predicting New Articles ---")

#     new_articles = [
#         "Heavy rainfall in Kerala leads to massive urban flooding and infrastructure damage.",
#         "International summit concludes with new carbon tax agreements for 2027.",
#         "Researchers discover a new species of drought-resistant wheat in Rajasthan."
#     ]

#     new_embeddings = embedding_model.encode(new_articles)
#     predictions = classifier.predict(new_embeddings)
#     probabilities = classifier.predict_proba(new_embeddings)

#     for text, pred, prob in zip(new_articles, predictions, probabilities):
#         label = label_encoder.inverse_transform([pred])[0]
#         confidence = np.max(prob) * 100

#         print(f"\nNews: {text}")
#         print(f"Predicted Action Type: {label}")
#         print(f"Confidence: {confidence:.2f}%")
#         print("-" * 50)


# if __name__ == "__main__":
#     main()




























# import os
# import pandas as pd
# import numpy as np

# from sentence_transformers import SentenceTransformer
# from sklearn.svm import SVC
# from sklearn.model_selection import train_test_split, GridSearchCV
# from sklearn.metrics import classification_report, accuracy_score
# from sklearn.preprocessing import LabelEncoder
# from sklearn.utils.class_weight import compute_class_weight


# def main():

#     # ---------------------------------------------------
#     # 1. LOAD DATA
#     # ---------------------------------------------------
#     file_path = r'C:\final_year_project\climate_action_full_analysis.csv'

#     if not os.path.exists(file_path):
#         print(f"Error: File not found at {file_path}")
#         return

#     df = pd.read_csv(file_path, encoding='cp1252')

#     # Clean data
#     df['date'] = pd.to_datetime(df['date'], dayfirst=True, errors='coerce')
#     df = df.dropna(subset=['date', 'title', 'description', 'Action_Type']).reset_index(drop=True)

#     # Combine text
#     df["text"] = df["title"].fillna('') + " " + df["description"].fillna('')

#     # Encode labels
#     label_encoder = LabelEncoder()
#     y = label_encoder.fit_transform(df["Action_Type"])

#     # ---------------------------------------------------
#     # 2. TRAIN / TEST SPLIT
#     # ---------------------------------------------------
#     X_train, X_test, y_train, y_test = train_test_split(
#         df["text"],
#         y,
#         test_size=0.2,
#         random_state=42,
#         stratify=y
#     )

#     # ---------------------------------------------------
#     # 3. GENERATE BERT EMBEDDINGS
#     # ---------------------------------------------------
#     print("Generating BERT embeddings...")
#     embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

#     X_train_embeddings = embedding_model.encode(X_train.tolist(), show_progress_bar=True)
#     X_test_embeddings = embedding_model.encode(X_test.tolist(), show_progress_bar=True)

#     # ---------------------------------------------------
#     # 4. HANDLE CLASS IMBALANCE
#     # ---------------------------------------------------
#     class_weights = compute_class_weight(
#         class_weight="balanced",
#         classes=np.unique(y_train),
#         y=y_train
#     )

#     class_weight_dict = dict(enumerate(class_weights))

#     # ---------------------------------------------------
#     # 5. HYPERPARAMETER TUNING (GRID SEARCH) – RBF SVM
#     # ---------------------------------------------------
#     print("Tuning RBF SVM hyperparameters...")

#     param_grid = {
#         "C": [0.1, 0.5, 1, 2],
#         "gamma": ['scale', 0.01, 0.1, 1]
#     }

#     base_svm = SVC(
#         kernel='rbf',
#         class_weight=class_weight_dict,
#         probability=True  # Needed for confidence scores
#     )

#     grid = GridSearchCV(
#         base_svm,
#         param_grid,
#         cv=5,
#         scoring='f1_macro',
#         n_jobs=-1
#     )

#     grid.fit(X_train_embeddings, y_train)

#     print("Best Parameters:", grid.best_params_)
#     print("Best CV Macro-F1:", round(grid.best_score_, 3))

#     classifier = grid.best_estimator_

#     # ---------------------------------------------------
#     # 6. FINAL EVALUATION
#     # ---------------------------------------------------
#     print("\n--- FINAL MODEL EVALUATION ---")

#     y_pred = classifier.predict(X_test_embeddings)

#     accuracy = accuracy_score(y_test, y_pred)
#     print("Accuracy:", round(accuracy, 3))

#     print("\nClassification Report:")
#     print(classification_report(y_test, y_pred))

#     # ---------------------------------------------------
#     # 7. REAL-TIME PREDICTION
#     # ---------------------------------------------------
#     print("\n--- Predicting New Articles ---")

#     new_articles = [
#         "Heavy rainfall in Kerala leads to massive urban flooding and infrastructure damage.",
#         "International summit concludes with new carbon tax agreements for 2027.",
#         "Researchers discover a new species of drought-resistant wheat in Rajasthan."
#     ]

#     new_embeddings = embedding_model.encode(new_articles)
#     predictions = classifier.predict(new_embeddings)
#     probabilities = classifier.predict_proba(new_embeddings)

#     for text, pred, prob in zip(new_articles, predictions, probabilities):
#         label = label_encoder.inverse_transform([pred])[0]
#         confidence = np.max(prob) * 100

#         print(f"\nNews: {text}")
#         print(f"Predicted Action Type: {label}")
#         print(f"Confidence: {confidence:.2f}%")
#         print("-" * 50)


# if __name__ == "__main__":
#     main()






















# import os
# import pandas as pd
# import numpy as np
# from sentence_transformers import SentenceTransformer
# from sklearn.svm import SVC
# from sklearn.model_selection import train_test_split
# from sklearn.metrics import classification_report, accuracy_score
# from sklearn.preprocessing import LabelEncoder, StandardScaler

# # --- 1. FEATURE ENGINEERING ---
# def get_custom_features(texts):
#     """
#     Extracts manual features to help the model distinguish 
#     Actionable vs Informational content.
#     """
#     # Specialized climate keywords based on your common dataset patterns
#     action_words = ['policy', 'agreement', 'ban', 'restrict', 'fund', 'implement', 
#                     'budget', 'signed', 'mandate', 'tax', 'subsidy', 'law', 'act']
#     info_words = ['reported', 'observed', 'flood', 'recorded', 'study', 'researchers', 
#                   'occurred', 'increase', 'data', 'deaths', 'damage', 'warning']
    
#     features = []
#     for text in texts:
#         t = str(text).lower()
#         # Count keyword occurrences
#         act_count = sum(t.count(w) for w in action_words)
#         info_count = sum(t.count(w) for w in info_words)
#         # Text length (Actionable texts are often slightly longer/more formal)
#         length = len(t.split())
#         features.append([act_count, info_count, length])
#     return np.array(features)

# def main():
#     # --- 2. DATA LOADING & PREPARATION ---
#     file_path = r'C:\final_year_project\climate_action_full_analysis.csv'
    
#     if not os.path.exists(file_path):
#         print(f"Error: File not found at {file_path}")
#         return

#     df = pd.read_csv(file_path, encoding='cp1252').dropna(subset=['title', 'description', 'Action_Type'])
#     # Combine Title and Description for a richer context
#     df["full_text"] = df["title"] + " " + df["description"]
    
#     le = LabelEncoder()
#     y = le.fit_transform(df["Action_Type"])
    
#     # --- 3. EMBEDDING GENERATION ---
#     print("Step 1: Generating Sentence-BERT Embeddings (all-MiniLM-L6-v2)...")
#     sbert_model = SentenceTransformer("all-MiniLM-L6-v2")
#     X_embeddings = sbert_model.encode(df["full_text"].tolist(), show_progress_bar=True)
    
#     print("Step 2: Extracting Custom Climate Keyword features...")
#     X_custom = get_custom_features(df["full_text"])
    
#     # Concatenate BERT vectors (384) with our custom features (3)
#     X_final = np.hstack((X_embeddings, X_custom))

#     # --- 4. TRAIN/TEST SPLIT ---
#     X_train, X_test, y_train, y_test = train_test_split(
#         X_final, y, test_size=0.2, random_state=42, stratify=y
#     )
    
#     # --- 5. SCALING & MODEL TRAINING ---
#     # Scaler is critical because Keyword Counts (1, 2, 3) are on a different scale than BERT vectors (-1 to 1)
#     scaler = StandardScaler()
#     X_train_scaled = scaler.fit_transform(X_train)
#     X_test_scaled = scaler.transform(X_test)

#     # SVC with C=10 for stronger classification and balanced weights for small datasets
#     classifier = SVC(C=10, kernel='rbf', gamma='scale', class_weight='balanced', probability=True)
    
#     print("Step 3: Training the Non-Linear SVM...")
#     classifier.fit(X_train_scaled, y_train)
    
#     # --- 6. EVALUATION ---
#     y_pred = classifier.predict(X_test_scaled)
#     print("\n" + "="*40)
#     print("FINAL MODEL EVALUATION (Test Set)")
#     print("="*40)
#     print(f"Overall Accuracy: {accuracy_score(y_test, y_pred):.4f}")
#     print("\nDetailed Classification Report:")
#     print(classification_report(y_test, y_pred, target_names=le.classes_))

#     # --- 7. REAL-TIME PREDICTION DEMO ---
#     print("\n" + "="*40)
#     print("REAL-TIME PREDICTION DEMO")
#     print("="*40)
    
#     demo_articles = [
#         "New legislation passed to phase out coal-powered plants by 2030.",
#         "Scientists record highest ever sea-surface temperatures in the Atlantic.",
#         "Local council implements a new carbon tax for heavy industrial vehicles.",
#         "Heavy rains caused a bridge to collapse in the northern district yesterday."
#     ]

#     # Process demo articles
#     demo_embeddings = sbert_model.encode(demo_articles)
#     demo_custom = get_custom_features(demo_articles)
#     demo_combined = np.hstack((demo_embeddings, demo_custom))
#     demo_scaled = scaler.transform(demo_combined)
    
#     # Predict
#     preds = classifier.predict(demo_scaled)
#     probs = classifier.predict_proba(demo_scaled)

#     for i, text in enumerate(demo_articles):
#         label = le.inverse_transform([preds[i]])[0]
#         confidence = np.max(probs[i]) * 100
#         print(f"Headline: {text}")
#         print(f"Prediction: {label}")
#         print(f"Confidence: {confidence:.2f}%")
#         print("-" * 30)

# if __name__ == "__main__":
#     main()





























import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
import numpy as np

def discover_keywords(file_path):
    # 1. Load data
    df = pd.read_csv(file_path, encoding='cp1252')
    
    # 2. CREATE the 'text' column first (to avoid the KeyError)
    df["text"] = df["title"].fillna('') + " " + df["description"].fillna('')
    
    # 3. Now drop rows where text or Action_Type is missing
    df = df.dropna(subset=['text', 'Action_Type'])
    # Filter out rows where text might just be a space
    df = df[df['text'].str.strip() != ""].reset_index(drop=True)
    
    print(f"Analyzing {len(df)} rows...")

    # 4. Initialize TF-IDF
    # ngram_range=(1, 2) looks for single words and 2-word phrases
    tfidf = TfidfVectorizer(stop_words='english', max_features=1000, ngram_range=(1, 2))
    X_tfidf = tfidf.fit_transform(df['text'])
    y = df['Action_Type']
    
    # 5. Get feature names
    feature_names = tfidf.get_feature_names_out()
    
    # 6. Calculate average TF-IDF score per word per class
    tfidf_df = pd.DataFrame(X_tfidf.toarray(), columns=feature_names)
    tfidf_df['CLASS_LABEL'] = y.values
    
    mean_tfidf = tfidf_df.groupby('CLASS_LABEL').mean()
    
    print("\n" + "="*30)
    print("TOP DATA-DRIVEN KEYWORDS")
    print("="*30)
    
    for category in mean_tfidf.index:
        print(f"\nCategory: {category}")
        # Get top 20 words for this specific category
        top_words = mean_tfidf.loc[category].sort_values(ascending=False).head(20)
        print(top_words.index.tolist())

if __name__ == "__main__":
    discover_keywords(r'C:\final_year_project\climate_action_full_analysis.csv')















