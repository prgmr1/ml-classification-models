from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score, f1_score, auc, matthews_corrcoef

from utility import generate_evaluation_metrics
import joblib

def train(X_train, X_test, y_train, y_test):
    # Create a KNN classifier model
    model = KNeighborsClassifier()

    # Fit the model to the training data
    model.fit(X_train, y_train)

    # Make predictions on the test data
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:,1]

    #Save the trained model to a file
    joblib.dump(model, "model/knn_model.pkl")

    # Calculate evaluation metrics
    # Calculate evaluation metrics
    return generate_evaluation_metrics(y_test, y_pred, y_prob, model_name="K-Nearest Neighbors Classifier" )