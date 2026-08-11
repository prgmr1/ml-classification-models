from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score, f1_score, roc_auc_score, matthews_corrcoef

def generate_evaluation_metrics(y_test, y_pred, y_prob=None, model_name=None):
    """
    Generate evaluation metrics for a classification model.

    Parameters:
    - y_test: The true labels of the test set.
    - y_pred: The predicted labels from the model.
    - y_prob: The predicted probabilities from the model.
    - model_name: The name of the model.

    Returns:
    A dictionary containing various evaluation metrics.
    """
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    mcc = matthews_corrcoef(y_test, y_pred)
    auc_score = roc_auc_score(y_test, y_prob if y_prob is not None else y_pred)

    print(f"Evaluation Metrics:{model_name if model_name else ''}")
    print(f"Accuracy: {accuracy}")  
    print(f"Precision: {precision}")
    print(f"Recall: {recall}")
    print(f"F1-Score: {f1}")
    print(f"Matthews Correlation Coefficient: {mcc}")
    print(f"AUC-ROC: {auc_score}")

    return {
        'accuracy': accuracy,
        'auc_score': auc_score,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'matthews_corrcoef': mcc,
        'y_test': y_test,
        'y_pred': y_pred
    }