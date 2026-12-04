import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, accuracy_score, roc_curve, auc, precision_recall_curve
from sklearn.calibration import calibration_curve
from FinalLR import predict_toss_decision as lr_predict
from FinalSVM import predict_toss_decision as svm_predict
import team_mapping
from sklearn.model_selection import GridSearchCV
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression

# Get user input for ground and team
ground_input, team_input = team_mapping.get_user_input()

# Load the dataset (for evaluation metrics)
file_path = '../../data/raw/kaggle_matches_2008_2017.csv'  # Path to the dataset
data = pd.read_csv(file_path)

# Data cleaning and preprocessing
relevant_columns = ['venue', 'toss_winner', 'toss_decision', 'winner']
data = data[relevant_columns].dropna()  # Drop missing values

# Encode categorical variables for machine learning
data = pd.get_dummies(data, columns=['venue', 'toss_winner'], drop_first=True)

# Define features (X) and target variable (y)
X = data.drop(['toss_decision', 'winner'], axis=1, errors='ignore')
y = (data['toss_decision'] == 'bat').astype(int)  # Target: 1 for bat, 0 for bowl

# Split the data into training and testing
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Hyperparameter tuning for SVM
svm_param_grid = {
    'C': [0.1, 1, 10],
    'kernel': ['linear', 'rbf'],
    'gamma': ['scale', 'auto']
}

svm_grid_search = GridSearchCV(SVC(probability=True), svm_param_grid, cv=5, scoring='accuracy')
svm_grid_search.fit(X_train, y_train)
print(f"Best SVM Parameters: {svm_grid_search.best_params_}")

# Hyperparameter tuning for Logistic Regression
lr_param_grid = {
    'C': [0.1, 1, 10],
    'solver': ['liblinear', 'saga']
}

lr_grid_search = GridSearchCV(LogisticRegression(), lr_param_grid, cv=5, scoring='accuracy')
lr_grid_search.fit(X_train, y_train)
print(f"Best LR Parameters: {lr_grid_search.best_params_}")

# After tuning, use the best model parameters
best_svm_model = svm_grid_search.best_estimator_
best_lr_model = lr_grid_search.best_estimator_

# Align user input with model features
input_data = pd.DataFrame([[ground_input, team_input]], columns=['venue', 'toss_winner'])
input_data = pd.get_dummies(input_data, columns=['venue', 'toss_winner'])
input_data = input_data.reindex(columns=X.columns, fill_value=0)

# Predict toss decision
lr_decision = best_lr_model.predict(input_data)[0]
svm_decision = best_svm_model.predict(input_data)[0]

# Interpret the decisions
def interpret_decision(decision):
    return "Bat" if decision == 1 else "Bowl"

# Display predictions for user input
print(f"Logistic Regression Decision for {team_input} at {ground_input}: {interpret_decision(lr_decision)}")
print(f"SVM Decision for {team_input} at {ground_input}: {interpret_decision(svm_decision)}")

# Use the best models for predictions on test data
y_pred_lr = best_lr_model.predict(X_test)
y_pred_svm = best_svm_model.predict(X_test)

# Accuracy comparison
accuracy_lr = accuracy_score(y_test, y_pred_lr)
accuracy_svm = accuracy_score(y_test, y_pred_svm)
print(f"Logistic Regression Accuracy: {accuracy_lr:.2f}")
print(f"SVM Accuracy: {accuracy_svm:.2f}")

# Visualizations

# 1. Confusion Matrix for Logistic Regression
conf_matrix_lr = confusion_matrix(y_test, y_pred_lr)
sns.heatmap(conf_matrix_lr, annot=True, fmt='d', cmap='Blues')
plt.title('Logistic Regression Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.show()

# 2. Confusion Matrix for SVM
conf_matrix_svm = confusion_matrix(y_test, y_pred_svm)
sns.heatmap(conf_matrix_svm, annot=True, fmt='d', cmap='Blues')
plt.title('SVM Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.show()

# 3. ROC Curve for Logistic Regression
fpr_lr, tpr_lr, _ = roc_curve(y_test, best_lr_model.predict_proba(X_test)[:, 1])
roc_auc_lr = auc(fpr_lr, tpr_lr)
plt.figure()
plt.plot(fpr_lr, tpr_lr, label=f'LR ROC curve (area = {roc_auc_lr:.2f})')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Logistic Regression ROC Curve')
plt.legend(loc="lower right")
plt.show()

# 4. ROC Curve for SVM
fpr_svm, tpr_svm, _ = roc_curve(y_test, best_svm_model.predict_proba(X_test)[:, 1])
roc_auc_svm = auc(fpr_svm, tpr_svm)
plt.figure()
plt.plot(fpr_svm, tpr_svm, label=f'SVM ROC curve (area = {roc_auc_svm:.2f})')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('SVM ROC Curve')
plt.legend(loc="lower right")
plt.show()

# 5. Precision-Recall Curve for Logistic Regression
precision_lr, recall_lr, _ = precision_recall_curve(y_test, best_lr_model.predict_proba(X_test)[:, 1])
plt.figure()
plt.plot(recall_lr, precision_lr, label='LR Precision-Recall curve')
plt.xlabel('Recall')
plt.ylabel('Precision')
plt.title('Logistic Regression Precision-Recall Curve')
plt.show()

# 6. Precision-Recall Curve for SVM
precision_svm, recall_svm, _ = precision_recall_curve(y_test, best_svm_model.predict_proba(X_test)[:, 1])
plt.figure()
plt.plot(recall_svm, precision_svm, label='SVM Precision-Recall curve')
plt.xlabel('Recall')
plt.ylabel('Precision')
plt.title('SVM Precision-Recall Curve')
plt.show()

# Print final conclusion based on accuracy
if accuracy_lr > accuracy_svm:
    print(f"Logistic Regression performed better with accuracy: {accuracy_lr:.2f}")
else:
    print(f"SVM performed better with accuracy: {accuracy_svm:.2f}")
