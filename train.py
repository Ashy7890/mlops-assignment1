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
