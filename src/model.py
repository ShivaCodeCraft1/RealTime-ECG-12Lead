"""
Model Module

Ridge Regression model for ECG lead reconstruction.

Author: ShivaCodeCraft1Build
Date: 2026-05-17
"""

import numpy as np
import pickle
from pathlib import Path
from typing import Optional, Dict, Tuple
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from src.logger import log


class ECGReconstructionModel:
    """Ridge Regression model for 12-lead ECG reconstruction."""
    
    def __init__(self, alpha: float = 1.0, random_state: int = 42):
        """
        Initialize model.
        
        Args:
            alpha: Regularization strength
            random_state: Random seed
        """
        self.alpha = alpha
        self.random_state = random_state
        self.model = Ridge(
            alpha=alpha,
            solver='auto',
            random_state=random_state
        )
        self.scaler_X = StandardScaler()
        self.scaler_y = StandardScaler()
        self.is_trained = False
        self.training_history = {}
        
        log.info(f"ECGReconstructionModel initialized with alpha={alpha}")
    
    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None
    ) -> Dict:
        """
        Train the model.
        
        Args:
            X_train: Input training data (n_samples, n_features)
            y_train: Target training data (n_samples, n_targets)
            X_val: Validation input (optional)
            y_val: Validation target (optional)
            
        Returns:
            Training history dictionary
        """
        try:
            # Reshape if needed
            if X_train.ndim > 2:
                X_train = X_train.reshape(X_train.shape[0], -1)
            if y_train.ndim > 2:
                y_train = y_train.reshape(y_train.shape[0], -1)
            
            log.info(f"Training with X shape: {X_train.shape}, y shape: {y_train.shape}")
            
            # Scale data
            X_train_scaled = self.scaler_X.fit_transform(X_train)
            y_train_scaled = self.scaler_y.fit_transform(y_train)
            
            # Train model
            self.model.fit(X_train_scaled, y_train_scaled)
            
            self.is_trained = True
            
            # Compute training metrics
            train_predictions = self.model.predict(X_train_scaled)
            train_loss = np.mean((train_predictions - y_train_scaled) ** 2)
            
            self.training_history = {
                "train_loss": float(train_loss),
                "n_features": X_train.shape[1],
                "n_targets": y_train.shape[1],
                "n_train_samples": X_train.shape[0],
            }
            
            # Validation metrics if provided
            if X_val is not None and y_val is not None:
                if X_val.ndim > 2:
                    X_val = X_val.reshape(X_val.shape[0], -1)
                if y_val.ndim > 2:
                    y_val = y_val.reshape(y_val.shape[0], -1)
                
                X_val_scaled = self.scaler_X.transform(X_val)
                y_val_scaled = self.scaler_y.transform(y_val)
                
                val_predictions = self.model.predict(X_val_scaled)
                val_loss = np.mean((val_predictions - y_val_scaled) ** 2)
                
                self.training_history["val_loss"] = float(val_loss)
                self.training_history["n_val_samples"] = X_val.shape[0]
            
            log.info(f"Model trained successfully. History: {self.training_history}")
            return self.training_history
        
        except Exception as e:
            log.error(f"Training failed: {str(e)}")
            raise
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Make predictions.
        
        Args:
            X: Input data (n_samples, n_features)
            
        Returns:
            Predictions (n_samples, n_targets)
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before prediction")
        
        try:
            if X.ndim > 2:
                X = X.reshape(X.shape[0], -1)
            
            X_scaled = self.scaler_X.transform(X)
            y_scaled_pred = self.model.predict(X_scaled)
            y_pred = self.scaler_y.inverse_transform(y_scaled_pred)
            
            return y_pred
        
        except Exception as e:
            log.error(f"Prediction failed: {str(e)}")
            raise
    
    def get_model_info(self) -> Dict:
        """Get model information and coefficients."""
        if not self.is_trained:
            return {"status": "not_trained"}
        
        return {
            "alpha": self.alpha,
            "is_trained": self.is_trained,
            "coefficients_shape": self.model.coef_.shape,
            "intercept_shape": self.model.intercept_.shape,
            "training_history": self.training_history,
        }
    
    def save_model(self, save_path: str):
        """
        Save model to disk.
        
        Args:
            save_path: Path to save model
        """
        try:
            model_dict = {
                'model': self.model,
                'scaler_X': self.scaler_X,
                'scaler_y': self.scaler_y,
                'alpha': self.alpha,
                'is_trained': self.is_trained,
                'training_history': self.training_history,
            }
            
            with open(save_path, 'wb') as f:
                pickle.dump(model_dict, f)
            
            log.info(f"Model saved to {save_path}")
        
        except Exception as e:
            log.error(f"Failed to save model: {str(e)}")
            raise
    
    def load_model(self, load_path: str):
        """
        Load model from disk.
        
        Args:
            load_path: Path to load model from
        """
        try:
            with open(load_path, 'rb') as f:
                model_dict = pickle.load(f)
            
            self.model = model_dict['model']
            self.scaler_X = model_dict['scaler_X']
            self.scaler_y = model_dict['scaler_y']
            self.alpha = model_dict['alpha']
            self.is_trained = model_dict['is_trained']
            self.training_history = model_dict['training_history']
            
            log.info(f"Model loaded from {load_path}")
        
        except Exception as e:
            log.error(f"Failed to load model: {str(e)}")
            raise