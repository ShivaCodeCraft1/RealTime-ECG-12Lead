#!/usr/bin/env python3
"""Train on real PTB-XL dataset."""

from src.data_loader import ECGDataLoader
from src.training import ECGTrainingPipeline
from src.config import CONFIG
from src.logger import log

# Load PTB-XL data
log.info("Loading PTB-XL dataset...")
loader = ECGDataLoader(sampling_rate=CONFIG.preprocessing.sampling_rate)
dataset = loader.load_ptb_xl_data(
    "data/raw/ptb-xl",
    test_size=0.2,
    max_samples=5000  # Use 5000 samples
)

# Print dataset stats
stats = loader.get_dataset_statistics(dataset)
log.info(f"Dataset statistics: {stats}")

# Train model
log.info("Starting training...")
pipeline = ECGTrainingPipeline(CONFIG)
history = pipeline.train(
    dataset,
    use_raw_features=True,
    validation_split=0.2,
    save_model_path="data/models/ecg_ridge_ptb_xl.pkl"
)

log.info(f"Training completed!")

# Generate predictions on test set
predictions = pipeline.predict_on_test_set(dataset, use_raw_features=True)
log.info(f"Predictions shape: {predictions.shape}")

print("\n" + "="*80)
print("TRAINING COMPLETE - PTB-XL")
print("="*80)
print(f"Model saved to: data/models/ecg_ridge_ptb_xl.pkl")
print(f"Training loss: {history['train_loss']:.6f}")
if 'val_loss' in history:
    print(f"Validation loss: {history['val_loss']:.6f}")
print(f"Test predictions shape: {predictions.shape}")
print("="*80)