"""
VoxSentinel — SVM / Gradient Boosting Detector
Classical ML classifiers for deepfake detection on MFCC statistical features.
Requires training on a labeled dataset (e.g., ASVspoof-2019, Fake-or-Real).
"""

import numpy as np
import joblib
from pathlib import Path
from typing import Tuple, Optional
from sklearn.svm import SVC
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import classification_report, accuracy_score

from config import MODELS_DIR


class SVMDetector:
    """
    SVM-based deepfake detector using MFCC statistical features.
    
    Expects pre-extracted statistical features (mean, std, skew, kurtosis, 
    median, min, max) per MFCC coefficient as input.
    """

    def __init__(self, classifier_type: str = "svm"):
        """
        Args:
            classifier_type: 'svm' or 'gradient_boosting'
        """
        self.classifier_type = classifier_type
        self.scaler = StandardScaler()
        self.model = None
        self._build_model()

    def _build_model(self):
        """Initialize the classifier."""
        if self.classifier_type == "svm":
            base_svm = SVC(
                kernel="rbf",
                C=10.0,
                gamma="scale",
                probability=True,
                class_weight="balanced",
            )
            # Wrap with calibration for better probability estimates
            self.model = CalibratedClassifierCV(base_svm, cv=3)
        elif self.classifier_type == "gradient_boosting":
            self.model = GradientBoostingClassifier(
                n_estimators=200,
                learning_rate=0.1,
                max_depth=5,
                min_samples_split=10,
                min_samples_leaf=5,
                subsample=0.8,
                random_state=42,
            )
        else:
            raise ValueError(f"Unknown classifier type: {self.classifier_type}")

    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
    ) -> dict:
        """
        Train the classifier on labeled data.
        
        Args:
            X_train: Training features (n_samples, n_features)
            y_train: Training labels (0=real, 1=fake)
            X_val: Optional validation features
            y_val: Optional validation labels
            
        Returns:
            Dictionary with training metrics.
        """
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        
        # Train
        self.model.fit(X_train_scaled, y_train)
        
        # Training metrics
        train_pred = self.model.predict(X_train_scaled)
        metrics = {
            "train_accuracy": float(accuracy_score(y_train, train_pred)),
            "train_report": classification_report(y_train, train_pred, output_dict=True),
        }

        # Validation metrics
        if X_val is not None and y_val is not None:
            X_val_scaled = self.scaler.transform(X_val)
            val_pred = self.model.predict(X_val_scaled)
            metrics["val_accuracy"] = float(accuracy_score(y_val, val_pred))
            metrics["val_report"] = classification_report(y_val, val_pred, output_dict=True)

        return metrics

    def predict(self, features: np.ndarray) -> Tuple[int, float]:
        """
        Predict whether audio is fake.
        
        Args:
            features: Statistical feature vector (1D) or batch (2D)
            
        Returns:
            (label, probability) — label 0=real, 1=fake
        """
        if features.ndim == 1:
            features = features.reshape(1, -1)

        features_scaled = self.scaler.transform(features)
        label = int(self.model.predict(features_scaled)[0])
        proba = float(self.model.predict_proba(features_scaled)[0, 1])

        return label, proba

    def save(self, name: str = "svm_detector"):
        """Save model and scaler to disk."""
        model_dir = Path(MODELS_DIR)
        model_dir.mkdir(parents=True, exist_ok=True)

        joblib.dump(self.model, model_dir / f"{name}_model.joblib")
        joblib.dump(self.scaler, model_dir / f"{name}_scaler.joblib")

    def load(self, name: str = "svm_detector"):
        """Load model and scaler from disk."""
        model_dir = Path(MODELS_DIR)

        model_path = model_dir / f"{name}_model.joblib"
        scaler_path = model_dir / f"{name}_scaler.joblib"

        if not model_path.exists():
            raise FileNotFoundError(f"No trained model found at {model_path}")

        self.model = joblib.load(model_path)
        self.scaler = joblib.load(scaler_path)

    def is_trained(self, name: str = "svm_detector") -> bool:
        """Check if a trained model exists."""
        model_path = Path(MODELS_DIR) / f"{name}_model.joblib"
        return model_path.exists()
