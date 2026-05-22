#!/usr/bin/env python3
"""Train on synthetic data for quick testing."""

from src.data_loader import ECGDataLoader
from src.training import ECGTrainingPipeline
from src.config import CONFIG
from src.logger import log

# Create synthetic dataset
log.info("Creating synthetic dataset...")
loader = ECGDataLoader(sampling_rate=CONFIG.preprocessing.sampling_rate)
dataset = loader.create_synthetic_data(
    n_samples=200,
    n_leads=12,
    duration=10.0,
    heart_rate=70,
    noise_level=0.05
)

# Train model
log.info("Starting training...")
pipeline = ECGTrainingPipeline(CONFIG)
history = pipeline.train(
    dataset,
    use_raw_features=True,
    validation_split=0.2,
    save_model_path="data/models/ecg_ridge_synthetic.pkl"
)

log.info(f"Training completed! History: {history}")

# Save dataset
loader.save_pickle_data(dataset, "data/processed/synthetic_train.pkl")

print("\n" + "="*80)
print("TRAINING COMPLETE")
print("="*80)
print(f"Model saved to: data/models/ecg_ridge_synthetic.pkl")
print(f"Training loss: {history['train_loss']:.6f}")
if 'val_loss' in history:
    print(f"Validation loss: {history['val_loss']:.6f}")
print("="*80)