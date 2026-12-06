"""
VoxSentinel — Training Script
Train SVM and CNN-LSTM detectors on deepfake audio datasets.

Usage:
    python train/train_detector.py --dataset_dir /path/to/dataset --model svm
    python train/train_detector.py --dataset_dir /path/to/dataset --model cnn_lstm

Dataset structure expected:
    dataset_dir/
    ├── real/        # Genuine audio files
    │   ├── sample1.wav
    │   ├── sample2.wav
    │   └── ...
    └── fake/        # Deepfake audio files
        ├── sample1.wav
        ├── sample2.wav
        └── ...

Supported datasets:
    - ASVspoof 2019 (reorganize into real/fake folders)
    - Fake-or-Real (already organized this way)
    - Any custom dataset with the above structure
"""

import sys
import os
import argparse
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import SAMPLE_RATE, N_MFCC, TRAIN_VAL_SPLIT


def load_dataset(dataset_dir: str, max_samples: int = None):
    """
    Load audio files from real/ and fake/ subdirectories.
    
    Returns:
        (file_paths, labels) — labels: 0=real, 1=fake
    """
    dataset_path = Path(dataset_dir)
    real_dir = dataset_path / "real"
    fake_dir = dataset_path / "fake"

    if not real_dir.exists() or not fake_dir.exists():
        raise FileNotFoundError(
            f"Dataset must have 'real/' and 'fake/' subdirectories. "
            f"Checked: {real_dir}, {fake_dir}"
        )

    audio_extensions = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}

    real_files = [
        f for f in real_dir.iterdir()
        if f.suffix.lower() in audio_extensions
    ]
    fake_files = [
        f for f in fake_dir.iterdir()
        if f.suffix.lower() in audio_extensions
    ]

    print(f"Found {len(real_files)} real and {len(fake_files)} fake samples")

    if max_samples:
        real_files = real_files[:max_samples // 2]
        fake_files = fake_files[:max_samples // 2]

    file_paths = real_files + fake_files
    labels = [0] * len(real_files) + [1] * len(fake_files)

    return file_paths, np.array(labels)


def extract_features_batch(file_paths, model_type: str = "svm"):
    """
    Extract features from all audio files.
    """
    from core.audio_processor import load_audio, normalize_volume
    from core.feature_extractor import (
        extract_mfcc, 
        extract_statistical_features,
        extract_mel_spectrogram,
        extract_cqt
    )

    features = []
    features_mel = []
    features_cqt = []
    valid_indices = []

    for i, fp in enumerate(file_paths):
        try:
            if (i + 1) % 100 == 0:
                print(f"  Processing {i+1}/{len(file_paths)}...")

            with open(fp, "rb") as f:
                waveform, sr = load_audio(f.read())
            waveform = normalize_volume(waveform)

            mfcc = extract_mfcc(waveform, sr)

            if model_type == "svm":
                stats = extract_statistical_features(mfcc)
                features.append(stats)
            else:
                # Fused CNN-LSTM features
                mel = extract_mel_spectrogram(waveform, sr)
                cqt = extract_cqt(waveform, sr)
                
                # Pad or truncate to fixed length (e.g., 300 frames)
                target_frames = 300
                
                def pad_feature(feat):
                    if feat.shape[1] < target_frames:
                        padded = np.zeros((feat.shape[0], target_frames), dtype=np.float32)
                        padded[:, :feat.shape[1]] = feat
                        return padded
                    else:
                        return feat[:, :target_frames]

                features.append(pad_feature(mfcc))
                features_mel.append(pad_feature(mel))
                features_cqt.append(pad_feature(cqt))

            valid_indices.append(i)

        except Exception as e:
            print(f"  Skipping {fp.name}: {e}")

    if model_type == "svm":
        return np.array(features), valid_indices
    else:
        return np.array(features), np.array(features_mel), np.array(features_cqt), valid_indices


def train_svm(X_train, y_train, X_val, y_val):
    """Train SVM detector."""
    from models.svm_detector import SVMDetector

    print("\n" + "=" * 60)
    print("Training SVM Detector")
    print("=" * 60)

    detector = SVMDetector(classifier_type="svm")
    metrics = detector.train(X_train, y_train, X_val, y_val)

    print(f"\nTraining accuracy: {metrics['train_accuracy']:.4f}")
    if "val_accuracy" in metrics:
        print(f"Validation accuracy: {metrics['val_accuracy']:.4f}")
        print("\nValidation Report:")
        report = metrics["val_report"]
        for label, data in report.items():
            if isinstance(data, dict):
                print(f"  {label}: precision={data.get('precision', 0):.3f} "
                      f"recall={data.get('recall', 0):.3f} "
                      f"f1={data.get('f1-score', 0):.3f}")

    detector.save("svm_detector")
    print("\nModel saved to models/weights/svm_detector_model.joblib")

    print("\n" + "=" * 60)
    print("Training Gradient Boosting Detector")
    print("=" * 60)

    gb_detector = SVMDetector(classifier_type="gradient_boosting")
    gb_metrics = gb_detector.train(X_train, y_train, X_val, y_val)

    print(f"\nTraining accuracy: {gb_metrics['train_accuracy']:.4f}")
    if "val_accuracy" in gb_metrics:
        print(f"Validation accuracy: {gb_metrics['val_accuracy']:.4f}")

    gb_detector.save("gb_detector")
    print("Model saved to models/weights/gb_detector_model.joblib")

    return metrics


def train_cnn_lstm(X_tr_mfcc, X_tr_mel, X_tr_cqt, y_tr, X_val_mfcc, X_val_mel, X_val_cqt, y_val):
    """Train CNN-LSTM detector."""
    from models.cnn_lstm import CNNLSTMDetector

    print("\n" + "=" * 60)
    print("Training Fused CNN-LSTM Detector")
    print("=" * 60)

    detector = CNNLSTMDetector()
    history = detector.train(
        X_tr_mfcc, X_tr_mel, X_tr_cqt, y_tr,
        X_val_mfcc, X_val_mel, X_val_cqt, y_val
    )

    print(f"\nFinal training accuracy: {history['train_acc'][-1]:.4f}")
    if history["val_acc"]:
        print(f"Final validation accuracy: {history['val_acc'][-1]:.4f}")
        print(f"Best validation loss: {min(history['val_loss']):.4f}")

    detector.save("cnn_lstm_detector")
    print("Model saved to models/weights/cnn_lstm_detector.pth")

    return history


def main():
    parser = argparse.ArgumentParser(
        description="Train VoxSentinel deepfake detectors"
    )
    parser.add_argument(
        "--dataset_dir",
        type=str,
        required=True,
        help="Path to dataset directory (must contain real/ and fake/ subdirs)",
    )
    parser.add_argument(
        "--model",
        type=str,
        choices=["svm", "cnn_lstm", "both"],
        default="both",
        help="Which model to train",
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        default=None,
        help="Maximum number of samples to use (for quick testing)",
    )
    parser.add_argument(
        "--val_split",
        type=float,
        default=TRAIN_VAL_SPLIT,
        help="Validation split ratio",
    )

    args = parser.parse_args()

    print("=" * 60)
    print("VoxSentinel — Model Training")
    print("=" * 60)
    print(f"Dataset: {args.dataset_dir}")
    print(f"Model:   {args.model}")
    print(f"Device:  ", end="")

    import torch
    print("CUDA" if torch.cuda.is_available() else "CPU")

    # Load dataset
    print("\nLoading dataset...")
    file_paths, labels = load_dataset(args.dataset_dir, args.max_samples)

    if args.model in ("svm", "both"):
        print("\nExtracting statistical features for SVM...")
        X_svm, valid_idx = extract_features_batch(file_paths, "svm")
        y_svm = labels[valid_idx]
        if len(y_svm) < 4:
            print("Warning: Dataset too small for validation split. Using all data for training.")
            X_train, y_train = X_svm, y_svm
            X_val, y_val = np.array([]), np.array([])
        else:
            X_train, X_val, y_train, y_val = train_test_split(
                X_svm, y_svm, test_size=args.val_split, random_state=42, stratify=y_svm
            )
        print(f"Train: {len(X_train)} samples, Val: {len(X_val)} samples")

        train_svm(X_train, y_train, X_val if len(X_val) > 0 else None, y_val if len(y_val) > 0 else None)

    if args.model in ("cnn_lstm", "both"):
        print("\nExtracting MFCC, Mel, and CQT features for CNN-LSTM...")
        X_mfcc, X_mel, X_cqt, valid_idx = extract_features_batch(file_paths, "cnn_lstm")
        y_cnn = labels[valid_idx]

        indices = np.arange(len(y_cnn))
        
        if len(y_cnn) < 4:
            print("Warning: Dataset too small for validation split. Using all data for training.")
            train_idx = indices
            val_idx = np.array([], dtype=int)
        else:
            train_idx, val_idx = train_test_split(
                indices, test_size=args.val_split, random_state=42, stratify=y_cnn
            )

        print(f"Train: {len(train_idx)} samples, Val: {len(val_idx)} samples")

        train_cnn_lstm(
            X_mfcc[train_idx], X_mel[train_idx], X_cqt[train_idx], y_cnn[train_idx],
            X_mfcc[val_idx] if len(val_idx) > 0 else None, 
            X_mel[val_idx] if len(val_idx) > 0 else None, 
            X_cqt[val_idx] if len(val_idx) > 0 else None, 
            y_cnn[val_idx] if len(val_idx) > 0 else None
        )

    print("\n" + "=" * 60)
    print("Training complete.")
    print("=" * 60)


if __name__ == "__main__":
    main()
