from src.logistic_regression import LogisticRegressionModel
from src.preprocessing import DiabetesPreprocessor
from src.evaluation import ModelEvaluator


def main():
     # Step 1: Load and preprocess the dataset
    print("Preparing data...")
    preprocessor = DiabetesPreprocessor()
    X_train, X_test, y_train, y_test = preprocessor.prepare_data(
        "data/diabetes.csv"
    )

    # Step 2: Create and train the Logistic Regression model
    print("Training the model...")
    model = LogisticRegressionModel()
    model.train(X_train, y_train)
    print("Model trained successfully!")

    # Use a custom classification threshold to improve recall
    custom_threshold = 0.4

    # Step 3: Predict diabetes classes and probabilities for the test set
    custom_predictions, _  = model.predict_with_threshold(
        X_test, threshold=custom_threshold
)

    # Step 4: Evaluate model performance on the test set
    print("\n--- Test Set Evaluation (Single Split) ---")


    evaluator = ModelEvaluator(
        y_true = y_test,
        y_pred = custom_predictions
    )

    evaluator.print_report()

    evaluator.print_confusion_matrix()

    evaluator.plot_confusion_matrix(filepath="confusion_matrix.png")


    # Step 5: Analyze feature importance using model coefficients
    print("\nAnalyzing Feature Importance...")
    
    # Retrieve feature names from the training data
    feature_names = X_train.columns.tolist() 
    
    # Extract and display feature importance values
    importance = model.get_feature_importance(feature_names)
    
    print("Feature Importance Weights:")
    for feature, weight in importance.items():
        print(f" - {feature}: {weight:.4f}")
        
    # Create and save the feature importance chart
    evaluator.plot_feature_importance(
        importance, 
        filepath="feature_importance.png")
    

    # Step 6: Collect patient information for a live prediction
    print("\n" + "=" * 50)
    print("🚀 SYSTEM: LIVE PATIENT PREDICTION")
    print("=" * 50)

    # Repeatedly ask for input until the user enters a valid numeric value
    def get_float(prompt):
        while True:
            try:
                return float(input(prompt))
            except ValueError:
                print("   ⚠️  Please enter a valid numeric value.")

    # Define features in the same order used during model training
    features = [
        "Pregnancies",
        "Glucose",
        "BloodPressure",
        "SkinThickness",
        "Insulin",
        "BMI",
        "DiabetesPedigreeFunction",
        "Age"
    ]

    # Store the user's input values in a dictionary
    patient_data = {}
    print("Please enter the following details:")
    for feat in features:
        patient_data[feat] = get_float(f" -> {feat}: ")

    # Step 7: Apply the same preprocessing used for the training data
    scaled_sample = preprocessor.preprocess_single_sample(patient_data)

    # Step 8: Predict diabetes status using the custom threshold
    prediction, probability = model.predict_with_threshold(
        scaled_sample, 
        threshold=custom_threshold
    )

    # Convert the positive-class probability to a percentage
    prob_percent = probability[0] * 100

    # Step 9: Display the final prediction result
    print("\n" + "-" * 30)
    print(f"DIABETES PROBABILITY: {prob_percent:.2f}%")

    if prediction[0] == 1:
        print("⚠️  Prediction: Diabetic")
    else:
        print("✅ Prediction: Healthy")
        print("-" * 30)



if __name__ == "__main__":
    main()
