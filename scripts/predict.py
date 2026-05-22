#!/usr/bin/env python3
"""Make predictions on new data."""

import numpy as np
from src.data_loader import ECGDataLoader
from src.training import ECGTrainingPipeline
from src.logger import log

# Load trained model
log.info("Loading trained model...")
from src.config import CONFIG
pipeline = ECGTrainingPipeline(CONFIG)
pipeline.model.load_model("data/models/ecg_ridge_synthetic.pkl")

# Load or create test data
loader = ECGDataLoader()
dataset = loader.create_synthetic_data(n_samples=10)

# Make predictions
log.info("Generating predictions...")
predictions = pipeline.predict_on_test_set(dataset, use_raw_features=True)

log.info(f"Predictions shape: {predictions.shape}")
log.info(f"First prediction stats:")
log.info(f"  Min: {np.min(predictions[0]):.4f}")
log.info(f"  Max: {np.max(predictions[0]):.4f}")
log.info(f"  Mean: {np.mean(predictions[0]):.4f}")

# Save predictions
np.save("data/results/predictions.npy", predictions)
log.info("Predictions saved to data/results/predictions.npy")