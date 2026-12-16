#!/usr/bin/env python
# coding: utf-8

# Import libraries and load dataset

# In[2]:


import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

from imblearn.over_sampling import SMOTE

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from sklearn.metrics import accuracy_score, precision_score, recall_score

df = pd.read_csv("synthetic_diabetes.csv")

print("Dataset shape:", df.shape)
print("\nColumn names:")
print(df.columns.tolist())

print("\nData types:")
print(df.dtypes)

print("\nMissing values:")
print(df.isnull().sum())

df.head()


# Stratified 80/20 train-test split

# In[3]:


TARGET = "diabetes"

X = df.drop(columns=[TARGET])
y = df[TARGET]

print("Original class distribution:")
print(y.value_counts())

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

def save_dataset(X_data, y_data, path):
    dataset = X_data.copy()
    dataset[TARGET] = y_data.to_numpy()
    dataset.to_csv(path, index=False)

save_dataset(X_train, y_train, "data/train_raw.csv")
save_dataset(X_test, y_test, "data/test_raw.csv")

print("\nTraining set shape:", X_train.shape)
print("Testing set shape:", X_test.shape)

print("\nTraining class distribution:")
print(y_train.value_counts())

print("\nTesting class distribution:")
print(y_test.value_counts())


# Min-Max scaling

# In[4]:


scaler = MinMaxScaler().set_output(transform="pandas")

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

save_dataset(
    X_train_scaled,
    y_train,
    "data/train_scaled.csv"
)

save_dataset(
    X_test_scaled,
    y_test,
    "data/test_scaled.csv"
)

print("Scaled training data:")
print(X_train_scaled.head())

print("\nTraining feature minimum values:")
print(X_train_scaled.min())

print("\nTraining feature maximum values:")
print(X_train_scaled.max())


# Apply SMOTE

# In[5]:


print("Class distribution before SMOTE:")
print(y_train.value_counts())

smote = SMOTE(random_state=42)

X_train_balanced, y_train_balanced = smote.fit_resample(
    X_train_scaled,
    y_train
)

save_dataset(
    X_train_balanced,
    y_train_balanced,
    "data/train_smote.csv"
)

print("\nClass distribution after SMOTE:")
print(y_train_balanced.value_counts())

print("\nBalanced training set shape:")
print(X_train_balanced.shape)

print("\nUnchanged testing class distribution:")
print(y_test.value_counts())


# Train and evaluate three classification models

# In[6]:


models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        random_state=42
    ),

    "Decision Tree": DecisionTreeClassifier(
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        random_state=42
    )
}

results = []

POSITIVE_LABEL = 1

for name, model in models.items():

    # Train on the balanced training dataset
    model.fit(X_train_balanced, y_train_balanced)

    # Combine the fitted scaler and trained classifier
    trained_pipeline = Pipeline([
        ("scaler", scaler),
        ("classifier", model)
    ])

    # Evaluate using the original test features
    y_pred = trained_pipeline.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(
        y_test, y_pred,
        pos_label=POSITIVE_LABEL,
        zero_division=0
    )

    recall = recall_score(
        y_test, y_pred,
        pos_label=POSITIVE_LABEL,
        zero_division=0
    )

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall
    })

    # Save the trained model
    filename = name.lower().replace(" ", "_")

    joblib.dump(
        trained_pipeline,
        f"models/{filename}.joblib"
    )

    print(f"{name} trained and saved successfully.")


# Display the model comparison table

# In[7]:


results_df = pd.DataFrame(results)

print("Model Comparison Table:\n")

print(
    results_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)


# Generate the comparison table for README.md

# In[8]:


print(
    results_df.to_markdown(
        index=False,
        floatfmt=".4f"
    )
)

