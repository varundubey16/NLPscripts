#importing the libs for our topic
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from nltk.sentiment.vader import SentimentIntensityAnalyzer
import string
import re
#loading the dataset in
data = pd.read_csv('fakenews.csv')
# func for preprocessing
def preprocess_text(text):
    text = text.lower() # converting text to lowercase
    text = text.translate(str.maketrans('', '', string.punctuation)) # remove punctuation
    text = re.sub('\s+', ' ', text).strip()# removing extra whitespace
    return text
# applying preprocessing to the 'text' column
data['text'] = data['text'].apply(preprocess_text)
#init the Sentiment Intensity Analyzer
sid = SentimentIntensityAnalyzer()
#func to get sentiment score
def get_sentiment_score(text):
    return sid.polarity_scores(text)['compound']
# adding a new column to the DataFrame to store sentiment scores
data['sentiment_score'] = data['text'].apply(get_sentiment_score)
# feature engineering
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(data['text'])
y = data['label']
# Multinomail selection, training & evaluation
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = MultinomialNB()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)
print(classification_report(y_test, y_pred))
conf_matrix = confusion_matrix(y_test, y_pred)
plt.matshow(conf_matrix, cmap=plt.cm.Blues)
plt.title('Confusion matrix')
plt.colorbar()
plt.ylabel('True label')
plt.xlabel('Predicted label')
plt.show()
# final visualization of evaluation metrics
plt.figure(figsize=(8, 6))
sns.histplot(data['sentiment_score'], bins=30, kde=True, color='blue')
plt.title('Distribution of Sentiment Scores')
plt.xlabel('Sentiment Score')
plt.ylabel('Frequency')
plt.show()
# Plotting a bar graph to show the distribution of fake and real news in the dataset
plt.figure(figsize=(8, 6))
data['label'].value_counts().plot(kind='bar', color=['blue', 'red'])
plt.title('Distribution of Fake and Real News')
plt.xlabel('Label')
plt.ylabel('Count')
plt.xticks(rotation=0)
plt.show()
# boxplot to visualize the distribution of sentiment scores for fake and real news
plt.figure(figsize=(8, 6))
sns.boxplot(x='label', y='sentiment_score', data=data)
plt.title('Distribution of Sentiment Scores for Fake and Real News')
plt.xlabel('Label')
plt.ylabel('Sentiment Score')
plt.show()
#histogram of sentiment scores for fake and real news separately
plt.figure(figsize=(10, 6))
sns.histplot(data[data['label'] == 'Fake']['sentiment_score'], bins=30, kde=True, color='red', label='Fake News')
sns.histplot(data[data['label'] == 'Real']['sentiment_score'], bins=30, kde=True, color='blue', label='Real News')
plt.title('Distribution of Sentiment Scores for Fake and Real News')
plt.xlabel('Sentiment Score')
plt.ylabel('Frequency')
plt.legend()
plt.show()

