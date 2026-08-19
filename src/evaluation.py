
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score
)

class ModelEvaluator:

    def __init__(self, y_true, y_pred):
        self.y_true = y_true
        self.y_pred = y_pred

    def get_accuracy (self):
        return accuracy_score(self.y_true, self.y_pred)

    def get_precision(self):
        return precision_score(self.y_true, self.y_pred)

    def get_recall(self):
        """ Precision focuses on the confidence of the model when it says positive.
            Recall focuses on not missing true positives.        
        """

        return recall_score(self.y_true, self.y_pred)
        
    def get_f1_score(self):
        return f1_score(self.y_true, self.y_pred)

    def print_report(self):
        print(f"Accuracy:  {self.get_accuracy():.4f}")
        print(f"Precision: {self.get_precision():.4f}")
        print(f"Recall:    {self.get_recall():.4f}")
        print(f"F1 Score:  {self.get_f1_score():.4f}")


    def get_confusion_matrix(self):
        """
        Calculates and returns the confusion matrix.
        """
    
        return confusion_matrix(self.y_true, self.y_pred)


    def print_confusion_matrix(self):
        """
        Calculates and prints the confusion matrix.
        """
        cm = self.get_confusion_matrix()
        print("\nConfusion Matrix:")
        print(f"TN = {cm[0, 0]}, FP = {cm[0, 1]}")
        print(f"FN = {cm[1, 0]}, TP = {cm[1, 1]}")


    def plot_confusion_matrix(self, filepath="confusion_matrix.png"):

        cm = self.get_confusion_matrix()

        plt.figure(figsize=(6, 5))
        sns.heatmap(
            cm, 
            annot=True, 
            fmt="d", 
            cmap="Blues", 
            cbar=False,
            xticklabels=['Predicted Healthy (0)', 'Predicted Diabetic (1)'],
            yticklabels=['Actual Healthy (0)', 'Actual Diabetic (1)'])

        plt.title("Confusion Matrix (Threshold = 0.4)", fontsize=12, pad=15)
        plt.ylabel("Actual Label", fontsize=10)
        plt.xlabel("Predicted Label", fontsize=10)

        plt.tight_layout()
        plt.savefig(filepath, dpi=300)
        plt.close() # Close the frame to free up RAM memory
        print(f"[INFO] Confusion matrix plot saved successfully to {filepath}")


    def plot_feature_importance(self, importance_dict, filepath="feature_importance.png"):
        """
        Draw a bar chart to show the importance of features.        
        """
        features = list(importance_dict.keys())
        values = list(importance_dict.values())

        plt.figure(figsize=(10, 6))
        
        # Draw a horizontal bar chart for better readability of feature names
        # Using a color spectrum for beauty 
        colors = sns.color_palette("RdYlGn_r", len(features))
        sns.barplot(x=values, y=features, palette=colors)

        plt.title("Feature Importance (Logistic Regression Coefficients)", fontsize=14)
        plt.xlabel("Coefficient Value (Impact on Prediction)", fontsize=12)
        plt.ylabel("Features", fontsize=12)
        
        plt.axvline(x=0, color='black', linestyle='--', linewidth=1) # خط صفر برای تمایز تاثیر مثبت و منفی
        
        plt.tight_layout()
        plt.savefig(filepath, dpi=300)
        plt.close()
        print(f"[INFO] Feature importance plot saved to {filepath}")
