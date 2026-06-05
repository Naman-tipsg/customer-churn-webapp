import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
import pickle

df = pd.read_csv("churn-bigml-80.csv")

# Convert Yes/No columns

binary_cols = [
    'International plan',
    'Voice mail plan'
]

le = LabelEncoder()

for col in binary_cols:
    df[col] = le.fit_transform(df[col])

# Features

X = df[[
    'Account length',
    'International plan',
    'Voice mail plan',
    'Number vmail messages',
    'Total day minutes',
    'Total eve minutes',
    'Total night minutes',
    'Total intl minutes',
    'Customer service calls',
    'Total day calls'
]]

y = df['Churn']

# Train test split

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# Model

model = RandomForestClassifier()

model.fit(X_train, y_train)

# Save model

pickle.dump(model, open('model.pkl', 'wb'))

print("Model Trained Successfully")