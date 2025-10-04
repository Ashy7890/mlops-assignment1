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
