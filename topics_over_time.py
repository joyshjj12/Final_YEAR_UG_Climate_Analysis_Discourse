import pandas as pd
import re
from bertopic import BERTopic

# 1. Load and Parse the Dataset
file_path = r'C:\final_year_project\news_outlet\DTE_climate_news_live.txt'

with open(file_path, 'r', encoding='utf-8') as f:
    content = f.read()

# Split by the double-line separator
entries = content.split('================================================================================')

data = []
for entry in entries:
    # Use Regex to extract TITLE and DATE
    title_match = re.search(r'TITLE: (.*)', entry)
    date_match = re.search(r'DATE: (\d{4}-\d{2}-\d{2})', entry)
    
    if title_match and date_match:
        data.append({
            "title": title_match.group(1).strip(),
            "date": date_match.group(1).strip()
        })

df = pd.DataFrame(data)\
# df['date'] = pd.to_datetime(df['date'])

# # 2. Fit BERTopic
# # We use the titles as our primary text source
# docs = df['title'].tolist()
# timestamps = df['date'].tolist()

# topic_model = BERTopic()
# topics, probs = topic_model.fit_transform(docs)

# # 3. Dynamic Topic Modeling (Topics over Time)
# topics_over_time = topic_model.topics_over_time(docs, timestamps, nr_bins=20)

# # 4. Visualize the Evolution
# fig = topic_model.visualize_topics_over_time(topics_over_time)
# fig.show()

# # Optional: Save the visualization as an interactive HTML file
# # fig.write_html("topic_evolution.html")


import pandas as pd

# 1. Convert the 'date' column to actual datetime objects
df['date'] = pd.to_datetime(df['date'])

# 2. Sort by date so the timeline is correct
df = df.sort_values('date')

# 3. Find the middle point
mid_index = len(df) // 2
period_1 = df.iloc[:mid_index]
period_2 = df.iloc[mid_index:]

# 4. Calculate stats for both
stats_1 = period_1['Action_Type'].value_counts(normalize=True) * 100
stats_2 = period_2['Action_Type'].value_counts(normalize=True) * 100

print(f"--- Comparison: Period 1 vs Period 2 ---")
print(f"Period 1 ({period_1['date'].min().date()} to {period_1['date'].max().date()}):")
print(f"  Actionable: {stats_1.get('Actionable (Policy/Advice/Action)', 0):.2f}%")

print(f"\nPeriod 2 ({period_2['date'].min().date()} to {period_2['date'].max().date()}):")
print(f"  Actionable: {stats_2.get('Actionable (Policy/Advice/Action)', 0):.2f}%")