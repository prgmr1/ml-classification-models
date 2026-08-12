import importlib

import pandas as pd
from sklearn.model_selection import train_test_split


#load the test data
def load_test_data():
    test_data = pd.read_csv("trainingdata/bank-additional-full.csv",sep=";")
    test_data = test_data.drop(columns=["duration"])
    return test_data


#train the models using the training data
def train_models(input_data, target_data):
    # One-hot encode categorical features so models can process them
    input_data_encoded = pd.get_dummies(input_data, drop_first=True)

    # Convert 'yes'/'no' to 1/0
    target_data = target_data.map({"no": 0, "yes": 1})

    # Split the data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(input_data_encoded, target_data, test_size=0.2, random_state=42)    

    models = {
        "knn": "knn",
        "logistic": "logistic_regression",
        "decision_tree": "decision_tree",
        "random_forest": "random_forest" ,
        "naive_bayes": "naive_bayes"
    }

    for model_name, module_path in models.items():
        print(f"Training {model_name} model...")
      # Dynamically import the module
        module = importlib.import_module(module_path)
        
        # Call the module's training function (assumes function name is 'train')
        # Pass the split training data instead of full input_data
        model_instance = module.train(X_train, X_test, y_train, y_test)
        
        print(f"{model_name} model trained and saved successfully.")

    return X_test.index

#main function to load the test data and train the models
if __name__ == "__main__":
    test_data = load_test_data()
    input_data = test_data.drop(columns=["y"])
    target_data = test_data["y"]

    test_index = train_models(input_data, target_data)
   
    # Save the untouched, original-schema rows for the held-out test
    # split as test_data.csv. Because these rows were excluded from
    # X_train/y_train above, they were never seen by any model during
    # training -- so results from the Streamlit app will match the
    # metrics reported in the README.
    test_data_raw = test_data.loc[test_index]
    test_data_raw.to_csv("test_data.csv", sep=";", index=False)
    print(f"Saved held-out test_data.csv with {len(test_data_raw)} rows "
             f"(never used in training).")
