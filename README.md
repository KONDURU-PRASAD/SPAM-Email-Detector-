# SPAM-Email-Detector
import pandas as pd
import string
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, f1_score
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

# Download NLTK data (run once)
import nltk
nltk.download('punkt')
nltk.download('stopwords')

# 1. Load Dataset
# SMS Spam Collection: https://archive.ics.uci.edu/ml/datasets/SMS+Spam+Collection
df = pd.read_csv('SMSSpamCollection', sep='\t', header=None, names=['label', 'message'])

# 2. Preprocess Text
def preprocess(text):
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    tokens = word_tokenize(text)
    tokens = [t for t in tokens if t not in stopwords.words('english')]
    return ' '.join(tokens)

df['clean_message'] = df['message'].apply(preprocess)

# 3. Convert Text to Numeric Features (TF-IDF)
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(df['clean_message'])
y = df['label'].map({'ham': 0, 'spam': 1})

# 4. Split Train/Test Sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 5. Train Models
nb_model = MultinomialNB()
nb_model.fit(X_train, y_train)
nb_pred = nb_model.predict(X_test)

lr_model = LogisticRegression(max_iter=1000)
lr_model.fit(X_train, y_train)
lr_pred = lr_model.predict(X_test)

# 6. Measure Performance
def print_scores(y_true, y_pred, model_name):
    print(f"\n{model_name} Results:")
    print("Accuracy:", accuracy_score(y_true, y_pred))
    print("Precision:", precision_score(y_true, y_pred))
    print("F1 Score:", f1_score(y_true, y_pred))

print_scores(y_test, nb_pred, "Naive Bayes")
print_scores(y_test, lr_pred, "Logistic Regression")
