from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split

from utility import generate_evaluation_metrics
import joblib

def train(X_train, X_test, y_train, y_test):
    # Create a decision tree classifier model
    model = DecisionTreeClassifier(random_state=42)

    # Fit the model to the training data
    model.fit(X_train, y_train)

    # Make predictions on the test data
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:,1]

    #Save the trained model to a file
    joblib.dump(model, "model/decision_tree_model.pkl")

    # Calculate evaluation metrics
    return generate_evaluation_metrics(y_test, y_pred, y_prob, model_name="Decision Tree Classifier")