#!/bin/bash
# ML Ops Assignment 1: create required files

# requirements
cat > requirements.txt <<'EOF'
numpy
pandas
scikit-learn>=1.0
joblib
EOF

# gitignore
cat > .gitignore <<'EOF'
__pycache__/
*.pyc
venv/
.env
models/
.ipynb_checkpoints/
EOF

# misc.py
cat > misc.py <<'PY'
import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error
import joblib

def load_data():
    data_url = "http://lib.stat.cmu.edu/datasets/boston"
    raw_df = pd.read_csv(data_url, sep="\s+", skiprows=22, header=None)
    data = np.hstack([raw_df.values[::2, :], raw_df.values[1::2, :2]])
    target = raw_df.values[1::2, 2]
    feature_names = ['CRIM','ZN','INDUS','CHAS','NOX','RM','AGE','DIS','RAD','TAX','PTRATIO','B','LSTAT']
    df = pd.DataFrame(data, columns=feature_names)
    df['MEDV'] = target
    return df

def split_df(df, test_size=0.2, random_state=42):
    X = df.drop(columns=['MEDV'])
    y = df['MEDV']
    return train_test_split(X, y, test_size=test_size, random_state=random_state)

def cross_validate_model(model, X, y, cv=5, scoring='neg_mean_squared_error'):
    scores = cross_val_score(model, X, y, cv=cv, scoring=scoring, error_score='raise')
    return -scores.mean()

def evaluate_model(model, X_test, y_test):
    preds = model.predict(X_test)
    mse = mean_squared_error(y_test, preds)
    return mse, preds

def save_model(model, path='models/model.joblib'):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(model, path)
PY

# train.py (Decision Tree)
cat > train.py <<'PY'
from misc import load_data, split_df, cross_validate_model, evaluate_model, save_model
from sklearn.tree import DecisionTreeRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

def main():
    print("Loading data...")
    df = load_data()
    X_train, X_test, y_train, y_test = split_df(df)

    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('model', DecisionTreeRegressor(random_state=42))
    ])

    avg_cv_mse = cross_validate_model(pipeline, df.drop(columns=['MEDV']), df['MEDV'])
    print(f"[DecisionTree] 5-fold CV average MSE: {avg_cv_mse:.4f}")

    pipeline.fit(X_train, y_train)
    test_mse, _ = evaluate_model(pipeline, X_test, y_test)
    print(f"[DecisionTree] Test MSE: {test_mse:.4f}")

    save_model(pipeline, path='models/dtree_model.joblib')
    print("Saved model to models/dtree_model.joblib")

if __name__ == '__main__':
    main()
PY

# train2.py (Kernel Ridge)
cat > train2.py <<'PY'
from misc import load_data, split_df, cross_validate_model, evaluate_model, save_model
from sklearn.kernel_ridge import KernelRidge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

def main():
    print("Loading data...")
    df = load_data()
    X_train, X_test, y_train, y_test = split_df(df)

    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('model', KernelRidge(kernel='rbf', alpha=1.0))
    ])

    avg_cv_mse = cross_validate_model(pipeline, df.drop(columns=['MEDV']), df['MEDV'])
    print(f"[KernelRidge] 5-fold CV average MSE: {avg_cv_mse:.4f}")

    pipeline.fit(X_train, y_train)
    test_mse, _ = evaluate_model(pipeline, X_test, y_test)
    print(f"[KernelRidge] Test MSE: {test_mse:.4f}")

    save_model(pipeline, path='models/kernelridge_model.joblib')
    print("Saved model to models/kernelridge_model.joblib")

if __name__ == '__main__':
    main()
PY

# README
cat > README.md <<'EOF'
# ML Ops Assignment 1

## Setup
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

## Run
python train.py
python train2.py
EOF

echo "✅ Project files created"
