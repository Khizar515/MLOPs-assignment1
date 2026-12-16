# Diabetes Classification Using Scikit-learn, Git and DVC

## Project Overview

This project implements a machine learning workflow for diabetes classification using a synthetic diabetes dataset. Scikit-learn is used for data preprocessing, model training and evaluation, while Git and DVC are used for source code and data version control.

## Dataset

The original dataset is synthetic_diabetes.csv. The original dataset and all processed dataset versions are tracked using DVC.

## Data Preprocessing

1. The dataset is divided into 80% training and 20% testing sets using stratified sampling.
2. Min-Max scaling is fitted on the training features and applied to both training and testing features.
3. SMOTE is applied only to the training dataset to balance the classes.
4. The original testing dataset is not resampled.
5. All processed dataset versions are saved and tracked using DVC.

## Classification Models

The following three Scikit-learn classification algorithms are trained:

- Logistic Regression
- Decision Tree
- Random Forest

All models are trained using the balanced training dataset and evaluated on the original held-out testing dataset using the scaling parameters learned from training.

## Model Evaluation Results

The models are evaluated using accuracy, precision and recall.

| Model               |   Accuracy |   Precision |   Recall |
|:--------------------|-----------:|------------:|---------:|
| Logistic Regression |     0.9600 |      0.9856 |   0.9520 |
| Decision Tree       |     1.0000 |      1.0000 |   1.0000 |
| Random Forest       |     1.0000 |      1.0000 |   1.0000 |

## DVC Tracking

The following artifacts are tracked using DVC:

- Original dataset
- Raw training and testing datasets
- Scaled training and testing datasets
- SMOTE-balanced training dataset
- Logistic Regression model
- Decision Tree model
- Random Forest model

The trained models are saved using Joblib. Each saved model includes the fitted Min-Max scaler and the trained classifier.

GitHub contains the source code, notebook, documentation and DVC metadata files. The dataset and model contents are stored in the local DVC cache.

## Running the Project

1. Install the dependencies: pip install -r requirements.txt
2. Make the DVC-tracked original dataset available in the project directory.
3. Execute assignment1.py or run the cells in assignment1.ipynb in order.
4. Run dvc status to verify DVC tracking.

## Conclusion

The three classification algorithms were trained and evaluated using the same training and testing workflow. Stratified sampling preserved the class distribution during splitting, Min-Max scaling normalized the features, and SMOTE balanced the training dataset without modifying the testing distribution. Git and DVC were used to maintain version control of the project.
