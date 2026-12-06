"""
VoxSentinel — CNN-LSTM Deepfake Detector
Deep learning model combining CNN for spatial features and BiLSTM for temporal patterns.
Trained on MFCC spectrograms for deepfake audio detection.
"""

import numpy as np
import torch
import torch.nn as nn
from pathlib import Path
from typing import Tuple, Optional

from config import (
    MODELS_DIR, N_MFCC, TRAIN_BATCH_SIZE, TRAIN_EPOCHS, TRAIN_LR,
)


class FusedCNNLSTM(nn.Module):
    """
    Concatenated CNN-LSTM architecture for audio deepfake detection.
    
    Architecture:
        Input 1: MFCC spectrogram (batch, 1, 40, time_frames)
        Input 2: Mel Spectrogram (batch, 1, 128, time_frames)
        Input 3: CQT / STFT (batch, 1, 84, time_frames)
        → 3 Parallel CNN blocks (BatchNorm + ReLU + MaxPool)
        → Concatenate flattened spatial features
        → BiLSTM
        → FC layers → Sigmoid
    """

    def __init__(self, hidden_size: int = 128, num_layers: int = 2):
        super().__init__()

        # Branch 1: MFCC (Freq dim: 40)
        self.cnn_mfcc = self._make_cnn_block(1)
        # Branch 2: Mel Spectrogram (Freq dim: 128)
        self.cnn_mel = self._make_cnn_block(1)
        # Branch 3: CQT (Freq dim: 84)
        self.cnn_cqt = self._make_cnn_block(1)

        # After 3 max-pools of (2,2), the freq dimension is divided by 8.
        # MFCC: 40 // 8 = 5
        # Mel: 128 // 8 = 16
        # CQT: 84 // 8 = 10
        # Channels output from last CNN block = 64
        
        cnn_feature_dim = 64 * (5 + 16 + 10)

        # BiLSTM
        self.lstm = nn.LSTM(
            input_size=cnn_feature_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=0.3,
        )

        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size * 2, 64),  # *2 for bidirectional
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(64, 1),
            nn.Sigmoid(),
        )

    def _make_cnn_block(self, in_channels: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(2, 2)),
            
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(2, 2)),
            
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(2, 2)),
        )

    def forward(self, mfcc: torch.Tensor, mel: torch.Tensor, cqt: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        """
        # CNN feature extraction
        out_mfcc = self.cnn_mfcc(mfcc)  # (batch, 64, 5, time/8)
        out_mel = self.cnn_mel(mel)     # (batch, 64, 16, time/8)
        out_cqt = self.cnn_cqt(cqt)     # (batch, 64, 10, time/8)

        batch, c, f1, t1 = out_mfcc.shape
        _, _, f2, t2 = out_mel.shape
        _, _, f3, t3 = out_cqt.shape

        # Ensure time dimension matches (due to pooling truncations, might differ by 1)
        min_t = min(t1, t2, t3)
        out_mfcc = out_mfcc[:, :, :, :min_t]
        out_mel = out_mel[:, :, :, :min_t]
        out_cqt = out_cqt[:, :, :, :min_t]

        # Reshape for LSTM: (batch, min_t, channels * freq)
        out_mfcc = out_mfcc.permute(0, 3, 1, 2).reshape(batch, min_t, c * f1)
        out_mel = out_mel.permute(0, 3, 1, 2).reshape(batch, min_t, c * f2)
        out_cqt = out_cqt.permute(0, 3, 1, 2).reshape(batch, min_t, c * f3)

        # Concatenate along the feature dimension
        fused = torch.cat([out_mfcc, out_mel, out_cqt], dim=2)  # (batch, min_t, c*(f1+f2+f3))

        # LSTM
        lstm_out, _ = self.lstm(fused)  # (batch, min_t, hidden*2)

        # Use last timestep output
        last_output = lstm_out[:, -1, :]  # (batch, hidden*2)

        # Classify
        output = self.classifier(last_output)

        return output


class CNNLSTMDetector:
    """
    Wrapper for CNN-LSTM deepfake detection model.
    Handles training, prediction, and model persistence.
    """

    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = FusedCNNLSTM().to(self.device)
        self._trained = False

    def train(
        self,
        X_train_mfcc: np.ndarray,
        X_train_mel: np.ndarray,
        X_train_cqt: np.ndarray,
        y_train: np.ndarray,
        X_val_mfcc: Optional[np.ndarray] = None,
        X_val_mel: Optional[np.ndarray] = None,
        X_val_cqt: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        epochs: int = TRAIN_EPOCHS,
        batch_size: int = TRAIN_BATCH_SIZE,
        lr: float = TRAIN_LR,
    ) -> dict:
        """
        Train the multi-branch CNN-LSTM model.
        """
        self.model.train()

        # Prepare data
        def to_tensor(arr):
            return torch.FloatTensor(arr).unsqueeze(1).to(self.device)

        X_tr_mfcc = to_tensor(X_train_mfcc)
        X_tr_mel = to_tensor(X_train_mel)
        X_tr_cqt = to_tensor(X_train_cqt)
        y_tr = torch.FloatTensor(y_train).unsqueeze(1).to(self.device)

        dataset = torch.utils.data.TensorDataset(X_tr_mfcc, X_tr_mel, X_tr_cqt, y_tr)
        loader = torch.utils.data.DataLoader(
            dataset, batch_size=batch_size, shuffle=True
        )

        # Optimizer and loss
        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, patience=5, factor=0.5
        )
        criterion = nn.BCELoss()

        history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
        best_val_loss = float("inf")
        patience_counter = 0

        for epoch in range(epochs):
            epoch_loss = 0.0
            correct = 0
            total = 0

            for b_mfcc, b_mel, b_cqt, batch_y in loader:
                optimizer.zero_grad()
                outputs = self.model(b_mfcc, b_mel, b_cqt)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()

                epoch_loss += loss.item()
                predicted = (outputs >= 0.5).float()
                correct += (predicted == batch_y).sum().item()
                total += batch_y.size(0)

            train_loss = epoch_loss / len(loader)
            train_acc = correct / total
            history["train_loss"].append(train_loss)
            history["train_acc"].append(train_acc)

            # Validation
            if X_val_mfcc is not None and y_val is not None:
                val_loss, val_acc = self._evaluate(X_val_mfcc, X_val_mel, X_val_cqt, y_val, criterion)
                history["val_loss"].append(val_loss)
                history["val_acc"].append(val_acc)
                scheduler.step(val_loss)

                # Early stopping
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    patience_counter = 0
                    self.save()  # Save best model
                else:
                    patience_counter += 1
                    if patience_counter >= 10:
                        print(f"Early stopping at epoch {epoch + 1}")
                        break

            if (epoch + 1) % 5 == 0:
                val_info = f" | val_loss={history['val_loss'][-1]:.4f} val_acc={history['val_acc'][-1]:.4f}" if X_val_mfcc is not None else ""
                print(f"Epoch {epoch+1}/{epochs} | loss={train_loss:.4f} acc={train_acc:.4f}{val_info}")

        self._trained = True
        return history

    def _evaluate(
        self,
        X_mfcc: np.ndarray,
        X_mel: np.ndarray,
        X_cqt: np.ndarray,
        y: np.ndarray,
        criterion: nn.Module,
    ) -> Tuple[float, float]:
        """Evaluate model on data."""
        self.model.eval()
        with torch.no_grad():
            x1 = torch.FloatTensor(X_mfcc).unsqueeze(1).to(self.device)
            x2 = torch.FloatTensor(X_mel).unsqueeze(1).to(self.device)
            x3 = torch.FloatTensor(X_cqt).unsqueeze(1).to(self.device)
            y_t = torch.FloatTensor(y).unsqueeze(1).to(self.device)
            outputs = self.model(x1, x2, x3)
            loss = criterion(outputs, y_t).item()
            predicted = (outputs >= 0.5).float()
            acc = (predicted == y_t).float().mean().item()
        self.model.train()
        return loss, acc

    def predict(self, mfcc: np.ndarray, mel: np.ndarray, cqt: np.ndarray) -> Tuple[int, float]:
        """
        Predict on single inputs.
        """
        self.model.eval()
        with torch.no_grad():
            x1 = torch.FloatTensor(mfcc).unsqueeze(0).unsqueeze(0).to(self.device)
            x2 = torch.FloatTensor(mel).unsqueeze(0).unsqueeze(0).to(self.device)
            x3 = torch.FloatTensor(cqt).unsqueeze(0).unsqueeze(0).to(self.device)
            prob = self.model(x1, x2, x3).item()
            label = 1 if prob >= 0.5 else 0
        return label, prob

    def save(self, name: str = "cnn_lstm_detector"):
        """Save model weights."""
        model_dir = Path(MODELS_DIR)
        model_dir.mkdir(parents=True, exist_ok=True)
        torch.save(self.model.state_dict(), model_dir / f"{name}.pth")

    def load(self, name: str = "cnn_lstm_detector"):
        """Load model weights."""
        model_path = Path(MODELS_DIR) / f"{name}.pth"
        if not model_path.exists():
            raise FileNotFoundError(f"No trained model found at {model_path}")
        self.model.load_state_dict(
            torch.load(model_path, map_location=self.device, weights_only=True)
        )
        self.model.eval()
        self._trained = True

    def is_trained(self, name: str = "cnn_lstm_detector") -> bool:
        """Check if a trained model exists."""
        return (Path(MODELS_DIR) / f"{name}.pth").exists()
