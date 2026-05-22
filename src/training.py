"""
Training Pipeline Module

Complete training pipeline orchestrator.

Author: ShivaCodeCraft1Build
Date: 2026-05-17
"""

import numpy as np
from typing import Optional, Tuple, Dict
from src.config import CONFIG
from src.logger import log
from src.preprocessing import ECGPreprocessor
from src.feature_extraction import ECGFeatureExtractor
from src.data_loader import ECGDataset, ECGDataLoader
from src.model import ECGReconstructionModel


class ECGTrainingPipeline:
    """Complete training pipeline for ECG reconstruction."""
    
    def __init__(self, config=None):
        """
        Initialize training pipeline.
        
        Args:
            config: Configuration object
        """
        self.config = config or CONFIG
        self.preprocessor = ECGPreprocessor(config.preprocessing)
        self.feature_extractor = ECGFeatureExtractor(config.preprocessing.sampling_rate)
        self.model = ECGReconstructionModel(
            alpha=config.model.alpha,
            random_state=config.model.random_state
        )
        self.training_history = {}
        
        log.info("ECGTrainingPipeline initialized")
    
    def preprocess_sample(self, signal: np.ndarray) -> np.ndarray:
        """
        Preprocess a single ECG signal.
        
        Args:
            signal: 1D or 2D signal
            
        Returns:
            Preprocessed signal
        """
        return self.preprocessor.preprocess(signal)
    
    def extract_features(self, signal: np.ndarray, use_raw: bool = True) -> np.ndarray:
        """
        Extract features from signal.
        
        Args:
            signal: 1D or 2D signal
            use_raw: Whether to use raw signal as features (faster)
            
        Returns:
            Feature vector
        """
        if use_raw:
            return self.feature_extractor.extract_raw_features(signal)
        else:
            return self.feature_extractor.extract_all_features(signal)
    
    def prepare_data_for_training(
        self,
        dataset: ECGDataset,
        use_raw_features: bool = True,
        validation_split: float = 0.2
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Prepare data for training: preprocess and extract features.
        
        Args:
            dataset: ECGDataset object
            use_raw_features: Use raw signal or extract features
            validation_split: Fraction for validation split
            
        Returns:
            X_train, y_train, X_val, y_val
        """
        log.info(f"Preparing data for training...")
        log.info(f"Input shape: {dataset.X_train.shape}, Target shape: {dataset.y_train.shape}")
        
        X_list = []
        y_list = []
        
        # Process each sample
        for i, (x_sample, y_sample) in enumerate(zip(dataset.X_train, dataset.y_train)):
            if (i + 1) % max(1, len(dataset.X_train) // 10) == 0:
                log.info(f"Processing sample {i+1}/{len(dataset.X_train)}")
            
            # Preprocess
            x_prep = self.preprocess_sample(x_sample)
            y_prep = self.preprocess_sample(y_sample)
            
            # Extract features
            x_feat = self.extract_features(x_prep, use_raw_features)
            y_feat = self.extract_features(y_prep, use_raw_features)
            
            X_list.append(x_feat)
            y_list.append(y_feat)
        
        X = np.array(X_list)
        y = np.array(y_list)
        
        log.info(f"Prepared data - X shape: {X.shape}, y shape: {y.shape}")
        
        # Split into train/validation
        n_val = int(len(X) * validation_split)
        indices = np.random.permutation(len(X))
        
        val_indices = indices[:n_val]
        train_indices = indices[n_val:]
        
        X_train = X[train_indices]
        y_train = y[train_indices]
        X_val = X[val_indices]
        y_val = y[val_indices]
        
        log.info(f"Train/val split: {len(train_indices)}/{len(val_indices)}")
        
        return X_train, y_train, X_val, y_val
    
    def train(
        self,
        dataset: ECGDataset,
        use_raw_features: bool = True,
        validation_split: float = 0.2,
        save_model_path: Optional[str] = None
    ) -> Dict:
        """
        Complete training pipeline.
        
        Args:
            dataset: ECGDataset object
            use_raw_features: Use raw signal or extract features
            validation_split: Validation split fraction
            save_model_path: Path to save trained model
            
        Returns:
            Training history dictionary
        """
        try:
            log.info("=" * 80)
            log.info("STARTING ECG RECONSTRUCTION TRAINING")
            log.info("=" * 80)
            
            # Prepare data
            X_train, y_train, X_val, y_val = self.prepare_data_for_training(
                dataset,
                use_raw_features=use_raw_features,
                validation_split=validation_split
            )
            
            # Train model
            log.info("Training Ridge Regression model...")
            history = self.model.train(X_train, y_train, X_val, y_val)
            
            self.training_history = history
            
            # Save model if requested
            if save_model_path:
                self.model.save_model(save_model_path)
                log.info(f"Model saved to {save_model_path}")
            
            log.info("=" * 80)
            log.info("TRAINING COMPLETED SUCCESSFULLY")
            log.info("=" * 80)
            log.info(f"Training history: {history}")
            
            return history
        
        except Exception as e:
            log.error(f"Training failed: {str(e)}")
            raise
    
    def predict_on_test_set(self, dataset: ECGDataset, use_raw_features: bool = True) -> np.ndarray:
        """
        Generate predictions on test set.
        
        Args:
            dataset: ECGDataset object
            use_raw_features: Use raw signal or extract features
            
        Returns:
            Predictions array (n_samples, n_timepoints, n_leads)
        """
        log.info(f"Generating predictions on test set ({len(dataset.X_test)} samples)...")
        
        predictions = []
        
        for i, x_sample in enumerate(dataset.X_test):
            if (i + 1) % max(1, len(dataset.X_test) // 10) == 0:
                log.info(f"Predicting sample {i+1}/{len(dataset.X_test)}")
            
            # Preprocess
            x_prep = self.preprocess_sample(x_sample)
            
            # Extract features
            x_feat = self.extract_features(x_prep, use_raw_features)
            
            # Predict
            y_pred_feat = self.model.predict(x_feat.reshape(1, -1))
            
            # Reshape to original form
            original_shape = dataset.y_test[i].shape
            y_pred = y_pred_feat.reshape(original_shape)
            
            predictions.append(y_pred)
        
        predictions = np.array(predictions)
        log.info(f"Predictions shape: {predictions.shape}")
        
        return predictions