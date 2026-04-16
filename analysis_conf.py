# import pandas as pd
# import matplotlib.pyplot as plt

# # 1. Define the local path
# file_path = r'C:\final_year_project\climate_action_full_analysis.csv'

# try:
#     # FIX: Added encoding='cp1252' to handle Windows special characters (like 0x92)
#     # on_bad_lines='skip' ensures the script doesn't crash if a row is formatted incorrectly
#     df = pd.read_csv(file_path, encoding='cp1252', on_bad_lines='skip')
    
#     # 2. Date Preprocessing
#     # dayfirst=True ensures DD-MM-YYYY format is parsed correctly
#     df['date'] = pd.to_datetime(df['date'], dayfirst=True, errors='coerce')
    
#     # Remove rows where the date is missing or couldn't be parsed
#     df = df.dropna(subset=['date']) 

#     # 3. Enhanced Categorization Logic
#     def categorize_topic(row):
#         # Combine title and description to search for keywords
#         text = (str(row['title']) + " " + str(row['description'])).lower()
        
#         if any(k in text for k in ['infrastructure', 'insurance', 'gdp', 'financial', 'investor', 'economic']):
#             return 'Infrastructure & Finance'
#         elif any(k in text for k in ['heat', 'temperature', 'warming', 'heatwave', '40c']):
#             return 'Extreme Heat'
#         elif any(k in text for k in ['reporting', 'brsr', 'ieefa', 'transition', 'policy', 'standard']):
#             return 'Policy & Compliance'
#         elif any(k in text for k in ['penguin', 'wildlife', 'antarctic', 'breeding', 'ecosystem', 'species']):
#             return 'Ecology & Wildlife'
#         elif any(k in text for k in ['flood', 'cyclone', 'landslide', 'storm', 'rain']):
#             return 'Water-related Disasters'
#         else:
#             return 'General Climate'

#     # Create the 'Topic' column
#     df['Topic'] = df.apply(categorize_topic, axis=1)

#     # 4. Generate Trends
#     # Grouping by Month to see a cleaner trend line
#     trend_df = df.groupby([df['date'].dt.to_period('M'), 'Topic']).size().unstack(fill_value=0)
#     trend_df.index = trend_df.index.to_timestamp()

#     # 5. Data Visualization
#     plt.figure(figsize=(14, 7))
    
#     for topic in trend_df.columns:
#         plt.plot(trend_df.index, trend_df[topic], marker='o', linewidth=2, label=topic)

#     plt.title('Frequency of Climate Topics Over Time', fontsize=16, fontweight='bold')
#     plt.xlabel('Date (Month)', fontsize=12)
#     plt.ylabel('Number of Reports / Articles', fontsize=12)
#     plt.grid(True, linestyle='--', alpha=0.5)
#     plt.legend(title='Key Topics', bbox_to_anchor=(1.05, 1), loc='upper left')
    
#     plt.tight_layout()
    
#     # Save the chart for your project report
#     output_image = 'climate_topic_trends.png'
#     plt.savefig(output_image, dpi=300)
#     plt.show()

#     print(f"--- Analysis Complete ---")
#     print(f"Total records processed: {len(df)}")
#     print(f"Chart saved as: {output_image}")

# except FileNotFoundError:
#     print(f"Error: The file at {file_path} was not found. Please check the path.")
# except Exception as e:
#     print(f"An unexpected error occurred: {e}")
































import pandas as pd
import numpy as np
from bertopic import BERTopic
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import Ridge # Robust linear model
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

# 1. Load Data
file_path = r'C:\final_year_project\climate_action_full_analysis.csv'
df = pd.read_csv(file_path, encoding='cp1252')

# 2. BERTopic with Stopword Removal
# This fixes Topic 0 being "the, and, of"
vectorizer_model = CountVectorizer(stop_words="english")
topic_model = BERTopic(vectorizer_model=vectorizer_model, calculate_probabilities=True)

docs = (df['title'].fillna('') + " " + df['description'].fillna('')).tolist()
topics, probs = topic_model.fit_transform(docs)

# 3. Feature Engineering
X_topics = pd.DataFrame(probs)
df['title_len'] = df['title'].fillna('').apply(len)
df['desc_len'] = df['description'].fillna('').apply(len)

# Combine features
X = pd.concat([X_topics, df[['title_len', 'desc_len']]], axis=1)
X.columns = [f'topic_{i}' for i in range(X_topics.shape[1])] + ['title_len', 'desc_len']
y = df['Confidence']

# 4. Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 5. Using Ridge Regression (Better for small datasets with many features)
model = Ridge(alpha=1.0)
model.fit(X_train, y_train)

# 6. Validation
y_pred = model.predict(X_test)
print(f"--- Final Refined Results ---")
print(f"MAE: {mean_absolute_error(y_test, y_pred):.4f}")
print(f"R-squared: {r2_score(y_test, y_pred):.4f}")

# 7. Identify the REAL topics now
print("\nCleaned Topic Keywords:")
print(topic_model.get_topic_info()[['Topic', 'Name', 'Count']].head(5))


def predict_new_confidence(new_title, new_desc):
    # 1. Process the new text
    combined_text = [new_title + " " + new_desc]
    
    # 2. Get topic probabilities (this returns a numpy array)
    topic_probs, _ = topic_model.transform(combined_text)
    
    # 3. Create feature DataFrames
    feat_topics = pd.DataFrame(topic_probs)
    feat_len = pd.DataFrame([[len(new_title), len(new_desc)]], columns=['title_len', 'desc_len'])
    
    # 4. Combine them
    X_new = pd.concat([feat_topics, feat_len], axis=1)
    
    # FIX: Convert all column names to STRINGS to resolve the TypeError
    X_new.columns = X_new.columns.astype(str)
    
    # 5. Predict
    prediction = model.predict(X_new)[0]
    return prediction

# Example Test
try:
    test_score = predict_new_confidence("Extreme Flood in Mumbai", "Heavy rainfall causes chaos in urban areas.")
    print(f"\nPredicted Confidence for new entry: {test_score:.4f}")
except Exception as e:
    print(f"Prediction Error: {e}")