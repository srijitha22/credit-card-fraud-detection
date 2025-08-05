import pickle
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import FunctionTransformer
from sklearn.base import BaseEstimator, TransformerMixin
from custom_transformers import AmountTransformer

# Create a custom transformer instead of using lambda
class AmountTransformer(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self
        
    def transform(self, X):
        return X.values.reshape(-1, 1)

# Load the dataset
df = pd.read_csv('new_farud_no_label.csv')

# Replace null values with an empty string
df = df.where(pd.notnull(df), '')

# Add a 'Label' column based on the 'Amount' column
df['Label'] = df['Amount'].apply(lambda x: 1 if x > 5000 else 0)

# Create feature extraction pipeline
preprocessor = ColumnTransformer(
    transformers=[
        ('text', CountVectorizer(), 'Description'),
        ('amount', AmountTransformer(), 'Amount')
    ])

# Create the complete pipeline
pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('classifier', LogisticRegression())
])

# Split the dataset
X = df[['Description', 'Amount']]
y = df['Label']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train the pipeline
pipeline.fit(X_train, y_train)

# Evaluate
print("Model Accuracy:", pipeline.score(X_test, y_test))

# Save the complete pipeline
with open('fraud_detection_pipeline.pkl', 'wb') as f:
    pickle.dump(pipeline, f)

print("Successfully Created the file as 'fraud_detection_pipeline.pkl'")