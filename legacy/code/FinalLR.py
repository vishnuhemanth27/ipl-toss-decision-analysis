#FinalLR.py - model implementation through Logistic Regression
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

# Load the dataset
file_path = '../../data/raw/kaggle_matches_2008_2017.csv'  # Path to the dataset
data = pd.read_csv(file_path)

# Data cleaning and preprocessing
relevant_columns = ['venue', 'toss_winner', 'toss_decision', 'winner']
data = data[relevant_columns].dropna()  # Drop missing values

# Create target variable: match_won indicates if toss decision helped the toss winner win the match
data['match_won'] = (data['toss_winner'] == data['winner']).astype(int)

# Encode categorical variables for machine learning
data = pd.get_dummies(data, columns=['venue', 'toss_winner'], drop_first=True)

# Define features (X) and target variable (y)
X = data.drop(['toss_decision', 'winner', 'match_won'], axis=1, errors='ignore')
y = (data['toss_decision'] == 'bat').astype(int)  # Target: 1 for bat, 0 for bowl

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train logistic regression model
model = LogisticRegression(max_iter=500)
model.fit(X_train, y_train)

# Function to predict toss decision
def predict_toss_decision(input_data):
    return model.predict(input_data)[0]
