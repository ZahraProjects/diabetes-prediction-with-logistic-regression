from sklearn.linear_model import LogisticRegression


class LogisticRegressionModel:
    """Handles training and prediction for logistic regression."""

    def __init__(self, class_weight='balanced', random_state=42):
        self.model = LogisticRegression(
            class_weight=class_weight,
            random_state=random_state,
            max_iter=1000
        )
        self.is_trained = False

    def train(self, X_train, y_train):
        self.model.fit(X_train, y_train)
        self.is_trained = True

    def predict(self, X_test):
        if not self.is_trained:
            raise ValueError("Model must be trained before prediction.")
        return self.model.predict(X_test)

    def predict_probability(self, X_test):
        if not self.is_trained:
            raise ValueError("Model must be trained before prediction.")
        return self.model.predict_proba(X_test)

    def predict_with_threshold(self, X_test, threshold=0.5):
        probabilities = self.predict_probability(X_test)[:, 1]
        predictions = (probabilities >= threshold).astype(int)
        return predictions, probabilities

    def get_feature_importance(self, feature_names):
        """
        Extracting model coefficients
        and associating them with feature names
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before getting feature importance.")

        coefficients = self.model.coef_[0]
        importance_map = dict(zip(feature_names, coefficients))
        sorted_importance = dict(
            sorted(importance_map.items(), key=lambda item: item[1], reverse=True)
        )
        return sorted_importance
