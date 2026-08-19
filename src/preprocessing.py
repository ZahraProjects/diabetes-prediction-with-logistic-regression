import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


class DiabetesPreprocessor:
    """
    Preprocessing pipeline for the diabetes classification dataset.

    Steps:
    1. Load data
    2. Inspect data
    3. Split features and target
    4. Split into train/test sets
    5. Replace invalid zero values using train medians
    6. Scale features using StandardScaler
    """

    def __init__(self, test_size=0.2, random_state=42):
        self.test_size = test_size
        self.random_state = random_state

        self.zero_invalid_columns = [
            "Glucose",
            "BloodPressure",
            "SkinThickness",
            "Insulin",
            "BMI"
        ]

        self.medians = {}
        self.scaler = StandardScaler()

    def load_data(self, file_path):
        """
        Load dataset from a CSV file.
        """
        try:
            df = pd.read_csv(file_path)
            print(f"[INFO] Data loaded successfully from {file_path}. Shape: {df.shape}")
            return df
        except FileNotFoundError:
            raise FileNotFoundError(f"File not found at path: {file_path}")

    def inspect_data(self, df):
        """
        Display basic information about the dataset.
        """
        print("\n--- Dataset Shape ---")
        print(df.shape)

        print("\n--- First 5 Rows ---")
        print(df.head())

        print("\n--- Dataset Info ---")
        print(df.info())

        print("\n--- Missing Values ---")
        print(df.isnull().sum())

        print("\n--- Invalid Zero Values ---")
        for col in self.zero_invalid_columns:
            print(f"{col}: {(df[col] == 0).sum()}")

        print("\n--- Statistical Summary ---")
        print(df.describe())

    def split_features_target(self, df):
        """
        Split dataset into features X and target y.
        """
        X = df.drop(columns=["Outcome"])
        y = df["Outcome"]
        self.feature_names = X.columns.tolist()
        return X, y

    def split_train_test(self, X, y):
        """
        Split data into training and testing sets.
        """
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=self.test_size,
            random_state=self.random_state,
            stratify=y
        )

        return X_train, X_test, y_train, y_test

    def handle_invalid_zeros_train_test(self, X_train, X_test):
        """
        Replace invalid zero values with median values calculated only from X_train.
        This prevents data leakage.
        """
        X_train_clean = X_train.copy()
        X_test_clean = X_test.copy()

        for col in self.zero_invalid_columns:
            X_train_clean[col] = X_train_clean[col].replace(0, np.nan)
            X_test_clean[col] = X_test_clean[col].replace(0, np.nan)

            median = X_train_clean[col].median()
            self.medians[col] = median

            X_train_clean[col] = X_train_clean[col].fillna(median)
            X_test_clean[col] = X_test_clean[col].fillna(median)

        print("[INFO] Invalid zero values replaced using train medians.")
        return X_train_clean, X_test_clean

    def scale_features(self, X_train, X_test):
        """
        Scale features using StandardScaler.
        The scaler is fitted only on X_train and then applied to X_test.
        """
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)

        X_train_scaled = pd.DataFrame(
            X_train_scaled,
            columns=X_train.columns,
            index=X_train.index
        )

        X_test_scaled = pd.DataFrame(
            X_test_scaled,
            columns=X_test.columns,
            index=X_test.index
        )

        print("[INFO] Feature scaling completed.")
        return X_train_scaled, X_test_scaled

    def analyze_correlations(self, df, target_column="Outcome"):
        """
        Analyze and print the correlation of each feature with the target column.
        """
        numeric_df = df.select_dtypes(include=['number'])
        correlations = numeric_df.corr()[target_column].sort_values(ascending=False)
        
        print("\n--- Correlation of Features with Target (Outcome) ---")
        print(correlations.drop(target_column))
        return correlations



    def prepare_data(self, file_path):
        """
        Run the full preprocessing pipeline.
        """
        df = self.load_data(file_path)

        self.analyze_correlations(df)
        
        X, y = self.split_features_target(df)

        X_train, X_test, y_train, y_test = self.split_train_test(X, y)

        X_train_clean, X_test_clean = self.handle_invalid_zeros_train_test(
            X_train,
            X_test
        )

        X_train_scaled, X_test_scaled = self.scale_features(
            X_train_clean,
            X_test_clean
        )

        return X_train_scaled, X_test_scaled, y_train, y_test


    def preprocess_single_sample(self, sample_dict):
        """
        Preprocess one new user sample for live prediction.
        """
        # Converting a Dictionary to a DataFrame
        sample_df = pd.DataFrame([sample_dict])

        # Ensure the columns are in the correct order
        sample_df = sample_df[self.feature_names]

        # Replacing invalid zeros
        for col in self.zero_invalid_columns:
            if sample_df.loc[0, col] == 0:
                sample_df.loc[0, col] = self.medians[col]

        # Normalization with a trained scaler
        sample_scaled = self.scaler.transform(sample_df)

        # Convert to DataFrame for model compatibility
        sample_scaled = pd.DataFrame(
            sample_scaled,
            columns=self.feature_names
        )

        return sample_scaled


if __name__ == "__main__":
    dataset_path = "data/diabetes.csv"

    preprocessor = DiabetesPreprocessor()

    try:
        df = preprocessor.load_data(dataset_path)
        preprocessor.inspect_data(df)

        X_train, X_test, y_train, y_test = preprocessor.prepare_data(dataset_path)

        print("\n--- Summary of Preprocessed Data ---")
        print("X_train shape:", X_train.shape)
        print("X_test shape:", X_test.shape)
        print("y_train shape:", y_train.shape)
        print("y_test shape:", y_test.shape)

        print("\n--- First 5 Rows of Scaled X_train ---")
        print(X_train.head())

        print("\n--- Stored Medians ---")
        print(preprocessor.medians)

    except Exception as e:
        print(f"[ERROR] {e}")
