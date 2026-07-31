from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score, f1_score, auc, matthews_corrcoef
import joblib
from sklearn.preprocessing import StandardScaler

from utility import generate_evaluation_metrics

def train(X_train, X_test, y_train, y_test):

    scaler = StandardScaler()
    
    # Fit scaler ONLY on training data, then transform both train and test sets
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    # Create a logistic regression model
    model = LogisticRegression(max_iter=1000)

    # Fit the model to the training data
    model.fit(X_train_scaled, y_train)

    # Make predictions on the test data
    y_pred = model.predict(X_test_scaled)

    #Save the trained model to a file
    joblib.dump(model, "model/logistic_regression_model.pkl")

    # Calculate evaluation metrics
    # Calculate evaluation metrics
    return generate_evaluation_metrics(y_test, y_pred, model_name="Logistic Regression Classifier")
