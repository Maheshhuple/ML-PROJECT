from flask import Flask, request, render_template
import pandas as pd
import re, string, nltk
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Download NLTK data
nltk.download('stopwords')
nltk.download('wordnet')

app = Flask(__name__)

# Load dataset
df = pd.read_csv('IMDB Dataset.csv')

# Set up preprocessing
stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def preprocess(text):
    text = re.sub(r'<.*?>', '', text)
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = text.lower()
    tokens = text.split()
    tokens = [lemmatizer.lemmatize(word) for word in tokens if word not in stop_words]
    return ' '.join(tokens)

# Clean data
df['cleaned_review'] = df['review'].apply(preprocess)
df['label'] = df['sentiment'].map({'positive': 1, 'negative': 0})

# Count positive and negative reviews
positive_count = df['label'].sum()
negative_count = len(df) - positive_count

# Train model
X_train, X_test, y_train, y_test = train_test_split(df['cleaned_review'], df['label'], test_size=0.2, random_state=42)
vectorizer = TfidfVectorizer(max_features=5000)
X_train_vec = vectorizer.fit_transform(X_train)

model = LogisticRegression()
model.fit(X_train_vec, y_train)

def predict_sentiment(text):
    processed = preprocess(text)
    vec = vectorizer.transform([processed])
    pred = model.predict(vec)[0]
    return "Positive" if pred == 1 else "Negative"

@app.route('/', methods=['GET', 'POST'])
def index():
    prediction = None
    if request.method == 'POST':
        review = request.form['review']
        prediction = predict_sentiment(review)
    return render_template('index.html',
                           prediction=prediction,
                           positive_count=positive_count,
                           negative_count=negative_count)

if __name__ == '__main__':
    app.run(debug=True)
