import os
import pandas as pd
import joblib
import mlflow
import xgboost as xgb
from sklearn.model_selection import GridSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, accuracy_score, f1_score, precision_score, recall_score

def main():
    # Path settings
    data_dir = "tourism_project/data"
    train_path = os.path.join(data_dir, "train.csv")
    test_path = os.path.join(data_dir, "test.csv")

    print("Loading split datasets...")
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    # Define Target and features
    target_col = 'ProdTaken'
    X_train = train_df.drop(columns=[target_col])
    y_train = train_df[target_col]
    X_test = test_df.drop(columns=[target_col])
    y_test = test_df[target_col]

    # Identify numerical and categorical columns
    num_cols = X_train.select_dtypes(include=['int64', 'float64']).columns.tolist()
    cat_cols = X_train.select_dtypes(include=['object', 'category']).columns.tolist()

    print(f"Numerical columns: {num_cols}")
    print(f"Categorical columns: {cat_cols}")

    # Create preprocessor
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), num_cols),
            ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cat_cols)
        ]
    )

    # Define pipeline with XGBoost
    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', xgb.XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42))
    ])

    # Define Hyperparameter grid
    param_grid = {
        'classifier__n_estimators': [50, 100],
        'classifier__max_depth': [3, 5, 7],
        'classifier__learning_rate': [0.05, 0.1]
    }

    print("Starting Hyperparameter Tuning with GridSearchCV...")
    grid_search = GridSearchCV(
        pipeline,
        param_grid=param_grid,
        cv=3,
        scoring='f1',
        verbose=1,
        n_jobs=-1
    )

    # Set MLflow experiment name
    mlflow.set_experiment("Tourism_Product_Prediction")

    with mlflow.start_run():
        grid_search.fit(X_train, y_train)
        best_model = grid_search.best_estimator_
        best_params = grid_search.best_params_

        print(f"Best parameters found: {best_params}")

        # Log grid search hyperparameters to MLflow
        for key, val in best_params.items():
            mlflow.log_param(key, val)

        # Predictions
        y_pred = best_model.predict(X_test)

        # Metrics calculation
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)

        print("Classification Report:")
        print(classification_report(y_test, y_pred))

        # Log metrics to MLflow
        mlflow.log_metric("accuracy", acc)
        mlflow.log_metric("precision", prec)
        mlflow.log_metric("recall", rec)
        mlflow.log_metric("f1_score", f1)

        # Ensure target deployment folder exists
        deployment_dir = "tourism_project/deployment"
        os.makedirs(deployment_dir, exist_ok=True)

        model_output_path = os.path.join(deployment_dir, "model.joblib")
        joblib.dump(best_model, model_output_path)
        print(f"Best model saved successfully to: {model_output_path}")

if __name__ == '__main__':
    main()