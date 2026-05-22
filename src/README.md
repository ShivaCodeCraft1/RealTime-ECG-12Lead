# 12-Lead ECG Reconstruction from 3 Wearable Electrodes

**Project Goal:** Reconstruct all 12 ECG leads from just 3 input wearable electrodes using machine learning (Ridge Regression).

## 📋 Overview

This project implements a complete machine learning pipeline to reconstruct the standard 12-lead ECG from minimal wearable electrode data. It includes:

- ✅ Butterworth bandpass filtering (0.5-100 Hz)
- ✅ Ridge Regression model for lead reconstruction
- ✅ Comprehensive preprocessing pipeline
- ✅ Feature extraction (raw, statistical, temporal, frequency, morphological)
- ✅ Support for multiple data sources (NumPy, PTB-XL, Synthetic)
- ✅ Production-grade modular code
- ✅ Evaluation metrics (Pearson correlation, RMSE, MAE, MAPE)

## 🏗️ Architecture
