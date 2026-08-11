from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score, f1_score, auc, matthews_corrcoef
import joblib
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from utility import generate_evaluation_metrics

def train(X_train, X_test, y_train, y_test):

   model_pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('classifier', LogisticRegression(max_iter=1000))
    ])
   # Fit pipeline on raw X_train (Pipeline automatically retains feature names!)
   model_pipeline.fit(X_train, y_train)

    # Make predictions on the test data
   y_pred = model_pipeline.predict(X_test)
   y_prob = model_pipeline.predict_proba(X_test)[:, 1]

    #Save the trained model to a file
   joblib.dump(model_pipeline, "model/logistic_regression_model.pkl")

    # Calculate evaluation metrics
    # Calculate evaluation metrics
   return generate_evaluation_metrics(y_test, y_pred, y_prob, model_name="Logistic Regression Classifier")
