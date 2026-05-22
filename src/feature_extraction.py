"""
Feature Extraction Module

Extract various types of features from ECG signals for machine learning.

Author: ShivaCodeCraft1Build
Date: 2026-05-17
"""

import numpy as np
from scipy import signal, fft
from scipy.stats import kurtosis, skew
from typing import Tuple, Dict, List
from src.logger import log


class ECGFeatureExtractor:
    """Extract features from ECG signals."""
    
    def __init__(self, sampling_rate: int = 500):
        """
        Initialize feature extractor.
        
        Args:
            sampling_rate: Sampling frequency in Hz
        """
        self.sampling_rate = sampling_rate
        log.info(f"ECGFeatureExtractor initialized with sampling rate: {sampling_rate} Hz")
    
    def extract_raw_features(self, signal_data: np.ndarray) -> np.ndarray:
        """
        Extract raw signal as features (flattened).
        
        Args:
            signal_data: 1D or 2D array of signals
            
        Returns:
            Flattened 1D array
        """
        if signal_data.ndim == 1:
            return signal_data.flatten()
        else:
            return signal_data.flatten()
    
    def extract_statistical_features(self, signal_data: np.ndarray) -> np.ndarray:
        """
        Extract statistical features.
        
        Features: mean, std, min, max, kurtosis, skewness, RMS
        
        Args:
            signal_data: 1D or 2D array
            
        Returns:
            1D array of statistical features
        """
        if signal_data.ndim == 1:
            signal_data = signal_data.reshape(1, -1)
        
        features = []
        for sig in signal_data:
            feat = [
                np.mean(sig),
                np.std(sig),
                np.min(sig),
                np.max(sig),
                np.max(sig) - np.min(sig),  # Peak-to-peak
                kurtosis(sig),
                skew(sig),
                np.sqrt(np.mean(sig**2)),  # RMS
                np.percentile(sig, 25),
                np.percentile(sig, 75),
            ]
            features.extend(feat)
        
        return np.array(features)
    
    def extract_temporal_features(self, signal_data: np.ndarray) -> np.ndarray:
        """
        Extract temporal/derivative features.
        
        Args:
            signal_data: 1D or 2D array
            
        Returns:
            1D array of temporal features
        """
        if signal_data.ndim == 1:
            signal_data = signal_data.reshape(1, -1)
        
        features = []
        for sig in signal_data:
            # First derivative (velocity)
            first_deriv = np.diff(sig)
            # Second derivative (acceleration)
            second_deriv = np.diff(first_deriv)
            
            feat = [
                np.mean(np.abs(first_deriv)),
                np.max(np.abs(first_deriv)),
                np.std(first_deriv),
                np.mean(np.abs(second_deriv)),
                np.max(np.abs(second_deriv)),
                np.std(second_deriv),
            ]
            features.extend(feat)
        
        return np.array(features)
    
    def extract_frequency_features(self, signal_data: np.ndarray, n_fft: int = 256) -> np.ndarray:
        """
        Extract frequency domain features using FFT.
        
        Args:
            signal_data: 1D or 2D array
            n_fft: Number of FFT points
            
        Returns:
            1D array of frequency features
        """
        if signal_data.ndim == 1:
            signal_data = signal_data.reshape(1, -1)
        
        features = []
        for sig in signal_data:
            # Compute FFT
            fft_vals = np.abs(fft.fft(sig, n=n_fft))[:n_fft//2]
            freqs = fft.fftfreq(n_fft, 1/self.sampling_rate)[:n_fft//2]
            
            # Frequency features
            feat = [
                np.max(fft_vals),  # Dominant frequency power
                np.argmax(fft_vals) * (self.sampling_rate / n_fft),  # Dominant frequency
                np.mean(fft_vals),
                np.std(fft_vals),
                np.sum(fft_vals[:int(n_fft/8)]),  # Power in 0-62.5 Hz (baseline)
                np.sum(fft_vals[int(n_fft/8):int(n_fft/4)]),  # Power in 62.5-125 Hz (ECG range)
            ]
            features.extend(feat)
        
        return np.array(features)
    
    def extract_morphological_features(self, signal_data: np.ndarray) -> np.ndarray:
        """
        Extract morphological features.
        
        Args:
            signal_data: 1D or 2D array
            
        Returns:
            1D array of morphological features
        """
        if signal_data.ndim == 1:
            signal_data = signal_data.reshape(1, -1)
        
        features = []
        for sig in signal_data:
            # Zero crossings
            zero_crossings = np.sum(np.abs(np.diff(np.sign(sig)))) / 2
            
            # Peak detection
            peaks, _ = signal.find_peaks(sig)
            troughs, _ = signal.find_peaks(-sig)
            
            feat = [
                len(peaks),  # Number of peaks
                len(troughs),  # Number of troughs
                zero_crossings,  # Zero crossings
                np.mean(np.diff(peaks)) if len(peaks) > 1 else 0,  # Mean peak distance
                np.std(np.diff(peaks)) if len(peaks) > 1 else 0,  # Peak distance std
            ]
            features.extend(feat)
        
        return np.array(features)
    
    def detect_r_peaks(self, signal_data: np.ndarray, prominence: float = 0.5) -> List[int]:
        """
        Detect R-peaks in ECG signal using peak detection.
        
        Args:
            signal_data: 1D ECG signal
            prominence: Peak prominence threshold
            
        Returns:
            List of R-peak indices
        """
        peaks, _ = signal.find_peaks(signal_data, prominence=prominence)
        return peaks.tolist()
    
    def calculate_heart_rate(self, r_peaks: List[int], sampling_rate: int = None) -> float:
        """
        Calculate heart rate from R-peak indices.
        
        Args:
            r_peaks: List of R-peak indices
            sampling_rate: Sampling rate (default to self.sampling_rate)
            
        Returns:
            Heart rate in BPM
        """
        if sampling_rate is None:
            sampling_rate = self.sampling_rate
        
        if len(r_peaks) < 2:
            return 0.0
        
        # Calculate average RR interval
        rr_intervals = np.diff(r_peaks) / sampling_rate  # in seconds
        mean_rr = np.mean(rr_intervals)
        
        # Convert to BPM
        heart_rate = 60.0 / mean_rr if mean_rr > 0 else 0.0
        return float(heart_rate)
    
    def extract_all_features(self, signal_data: np.ndarray, include_raw: bool = False) -> np.ndarray:
        """
        Extract all feature types combined.
        
        Args:
            signal_data: 1D or 2D array
            include_raw: Whether to include raw signal as features
            
        Returns:
            1D array of all features concatenated
        """
        features_list = []
        
        # Statistical features
        stat_feat = self.extract_statistical_features(signal_data)
        features_list.append(stat_feat)
        
        # Temporal features
        temp_feat = self.extract_temporal_features(signal_data)
        features_list.append(temp_feat)
        
        # Frequency features
        freq_feat = self.extract_frequency_features(signal_data)
        features_list.append(freq_feat)
        
        # Morphological features
        morph_feat = self.extract_morphological_features(signal_data)
        features_list.append(morph_feat)
        
        # Concatenate all features
        all_features = np.concatenate(features_list)
        
        log.debug(f"Extracted {len(all_features)} features from signal")
        
        return all_features
    
    def get_feature_names(self) -> List[str]:
        """Get names of all extracted features."""
        names = []
        
        # Statistical features
        for i in range(1, 4):  # 3 signals
            names.extend([
                f"signal_{i}_mean",
                f"signal_{i}_std",
                f"signal_{i}_min",
                f"signal_{i}_max",
                f"signal_{i}_ptp",
                f"signal_{i}_kurtosis",
                f"signal_{i}_skewness",
                f"signal_{i}_rms",
                f"signal_{i}_q25",
                f"signal_{i}_q75",
            ])
        
        # Temporal features
        for i in range(1, 4):
            names.extend([
                f"signal_{i}_mean_deriv1",
                f"signal_{i}_max_deriv1",
                f"signal_{i}_std_deriv1",
                f"signal_{i}_mean_deriv2",
                f"signal_{i}_max_deriv2",
                f"signal_{i}_std_deriv2",
            ])
        
        # Frequency features
        for i in range(1, 4):
            names.extend([
                f"signal_{i}_fft_max",
                f"signal_{i}_dominant_freq",
                f"signal_{i}_fft_mean",
                f"signal_{i}_fft_std",
                f"signal_{i}_power_low",
                f"signal_{i}_power_mid",
            ])
        
        # Morphological features
        for i in range(1, 4):
            names.extend([
                f"signal_{i}_n_peaks",
                f"signal_{i}_n_troughs",
                f"signal_{i}_zero_crossings",
                f"signal_{i}_mean_peak_dist",
                f"signal_{i}_std_peak_dist",
            ])
        
        return names