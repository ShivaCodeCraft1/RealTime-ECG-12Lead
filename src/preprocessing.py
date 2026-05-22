"""
Preprocessing Module

Signal preprocessing including Butterworth filtering, outlier removal, and normalization.

Author: ShivaCodeCraft1Build
Date: 2026-05-17
"""

import numpy as np
from scipy import signal
from typing import Tuple, Optional
from src.logger import log
from src.config import CONFIG


class ECGPreprocessor:
    """ECG signal preprocessing pipeline."""
    
    def __init__(self, config=None):
        """
        Initialize preprocessor with configuration.
        
        Args:
            config: PreprocessingConfig object
        """
        self.config = config or CONFIG.preprocessing
        self.filter_coefficients = None
        self._setup_filter()
        log.info(f"ECGPreprocessor initialized with sampling rate: {self.config.sampling_rate} Hz")
    
    def _setup_filter(self):
        """Setup Butterworth bandpass filter coefficients."""
        try:
            nyquist = self.config.sampling_rate / 2
            low = self.config.filter_config.lowcut / nyquist
            high = self.config.filter_config.highcut / nyquist
            
            # Ensure frequencies are in valid range
            low = np.clip(low, 1e-6, 0.9999)
            high = np.clip(high, 1e-6, 0.9999)
            
            self.b, self.a = signal.butter(
                self.config.filter_config.order,
                [low, high],
                btype='band'
            )
            log.debug(f"Butterworth filter configured: order={self.config.filter_config.order}, "
                     f"lowcut={self.config.filter_config.lowcut} Hz, "
                     f"highcut={self.config.filter_config.highcut} Hz")
        except Exception as e:
            log.error(f"Filter setup failed: {str(e)}")
            raise
    
    def apply_butterworth_filter(self, signal_data: np.ndarray) -> np.ndarray:
        """
        Apply Butterworth bandpass filter to signal.
        
        Uses zero-phase filtering (forward-backward) via filtfilt.
        
        Args:
            signal_data: 1D or 2D array of ECG signal
            
        Returns:
            Filtered signal with same shape
        """
        try:
            if signal_data.ndim == 1:
                filtered = signal.filtfilt(self.b, self.a, signal_data)
            else:
                filtered = np.array([signal.filtfilt(self.b, self.a, sig) for sig in signal_data])
            
            log.debug(f"Butterworth filter applied to signal shape {signal_data.shape}")
            return filtered
        except Exception as e:
            log.error(f"Filtering failed: {str(e)}")
            raise
    
    def remove_outliers(self, signal_data: np.ndarray, threshold: float = None) -> np.ndarray:
        """
        Remove outliers using Z-score method with interpolation.
        
        Args:
            signal_data: 1D or 2D array
            threshold: Z-score threshold (default from config)
            
        Returns:
            Signal with outliers replaced by interpolation
        """
        if not self.config.remove_outliers:
            return signal_data
        
        threshold = threshold or self.config.outlier_threshold
        
        try:
            if signal_data.ndim == 1:
                return self._remove_outliers_1d(signal_data, threshold)
            else:
                return np.array([self._remove_outliers_1d(sig, threshold) for sig in signal_data])
        except Exception as e:
            log.error(f"Outlier removal failed: {str(e)}")
            raise
    
    def _remove_outliers_1d(self, signal_1d: np.ndarray, threshold: float) -> np.ndarray:
        """Remove outliers from 1D signal."""
        z_scores = np.abs((signal_1d - np.mean(signal_1d)) / (np.std(signal_1d) + 1e-8))
        outlier_mask = z_scores > threshold
        
        if np.sum(outlier_mask) > 0:
            # Interpolate outliers
            indices = np.arange(len(signal_1d))
            signal_clean = np.interp(indices, indices[~outlier_mask], signal_1d[~outlier_mask])
            log.debug(f"Removed {np.sum(outlier_mask)} outliers from signal")
            return signal_clean
        
        return signal_1d
    
    def normalize_zscore(self, signal_data: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Z-score normalization: (X - mean) / std
        
        Args:
            signal_data: 1D or 2D array
            
        Returns:
            Normalized signal, means, stds
        """
        if signal_data.ndim == 1:
            mean = np.mean(signal_data)
            std = np.std(signal_data)
            normalized = (signal_data - mean) / (std + 1e-8)
            return normalized, np.array([mean]), np.array([std])
        else:
            means = np.mean(signal_data, axis=1, keepdims=True)
            stds = np.std(signal_data, axis=1, keepdims=True)
            normalized = (signal_data - means) / (stds + 1e-8)
            return normalized, means.flatten(), stds.flatten()
    
    def normalize_minmax(self, signal_data: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Min-max normalization: (X - min) / (max - min)
        
        Args:
            signal_data: 1D or 2D array
            
        Returns:
            Normalized signal, mins, maxs
        """
        if signal_data.ndim == 1:
            min_val = np.min(signal_data)
            max_val = np.max(signal_data)
            normalized = (signal_data - min_val) / (max_val - min_val + 1e-8)
            return normalized, np.array([min_val]), np.array([max_val])
        else:
            mins = np.min(signal_data, axis=1, keepdims=True)
            maxs = np.max(signal_data, axis=1, keepdims=True)
            normalized = (signal_data - mins) / (maxs - mins + 1e-8)
            return normalized, mins.flatten(), maxs.flatten()
    
    def preprocess(self, signal_data: np.ndarray) -> np.ndarray:
        """
        Complete preprocessing pipeline.
        
        Steps:
        1. Apply Butterworth filter
        2. Remove outliers
        3. Normalize signal
        
        Args:
            signal_data: Raw ECG signal
            
        Returns:
            Preprocessed signal
        """
        # Filter
        filtered = self.apply_butterworth_filter(signal_data)
        
        # Remove outliers
        cleaned = self.remove_outliers(filtered)
        
        # Normalize
        if self.config.normalize:
            normalized, _, _ = self.normalize_zscore(cleaned)
            return normalized
        
        return cleaned
    
    def get_signal_statistics(self, signal_data: np.ndarray) -> dict:
        """
        Compute signal statistics.
        
        Args:
            signal_data: 1D or 2D array
            
        Returns:
            Dictionary with statistics
        """
        if signal_data.ndim == 1:
            return {
                "mean": float(np.mean(signal_data)),
                "std": float(np.std(signal_data)),
                "min": float(np.min(signal_data)),
                "max": float(np.max(signal_data)),
                "rms": float(np.sqrt(np.mean(signal_data**2))),
            }
        else:
            return {
                "mean": np.mean(signal_data, axis=1).tolist(),
                "std": np.std(signal_data, axis=1).tolist(),
                "min": np.min(signal_data, axis=1).tolist(),
                "max": np.max(signal_data, axis=1).tolist(),
                "rms": np.sqrt(np.mean(signal_data**2, axis=1)).tolist(),
            }