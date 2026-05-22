"""
Data Loading Module

Load ECG data from various sources (NumPy, PTB-XL, Pickle).

Author: ShivaCodeCraft1Build
Date: 2026-05-17
"""

import numpy as np
import pickle
from pathlib import Path
from typing import Tuple, List, Optional, Dict
from dataclasses import dataclass
from src.logger import log


@dataclass
class ECGDataset:
    """Container for ECG dataset."""
    
    X_train: np.ndarray  # Input signals (samples, leads, samples)
    y_train: np.ndarray  # Target signals (samples, leads, samples)
    X_test: np.ndarray
    y_test: np.ndarray
    lead_names: List[str]
    sampling_rate: int
    metadata: Dict = None


class ECGDataLoader:
    """Load ECG data from various sources."""
    
    def __init__(self, sampling_rate: int = 500):
        """
        Initialize data loader.
        
        Args:
            sampling_rate: Sampling frequency in Hz
        """
        self.sampling_rate = sampling_rate
        log.info(f"ECGDataLoader initialized with sampling rate: {sampling_rate} Hz")
    
    def load_numpy_data(
        self,
        data_path: str,
        test_size: float = 0.2,
        random_seed: int = 42
    ) -> ECGDataset:
        """
        Load ECG data from NumPy file.
        
        Expected format: (n_samples, n_leads, n_timepoints)
        
        Args:
            data_path: Path to .npy file
            test_size: Fraction for test set
            random_seed: Random seed for split
            
        Returns:
            ECGDataset object
        """
        try:
            data = np.load(data_path)
            log.info(f"Loaded data from {data_path} with shape {data.shape}")
            
            if data.ndim != 3:
                raise ValueError(f"Expected 3D array, got {data.ndim}D")
            
            n_samples = data.shape[0]
            n_test = int(n_samples * test_size)
            
            np.random.seed(random_seed)
            indices = np.random.permutation(n_samples)
            
            test_indices = indices[:n_test]
            train_indices = indices[n_test:]
            
            # Assume first 3 leads are input, rest are output
            X_train = data[train_indices, :3, :]
            y_train = data[train_indices, :, :]
            X_test = data[test_indices, :3, :]
            y_test = data[test_indices, :, :]
            
            dataset = ECGDataset(
                X_train=X_train,
                y_train=y_train,
                X_test=X_test,
                y_test=y_test,
                lead_names=[f"Lead_{i}" for i in range(data.shape[1])],
                sampling_rate=self.sampling_rate,
                metadata={"source": "numpy", "path": str(data_path)}
            )
            
            log.info(f"Data split: train={X_train.shape[0]}, test={X_test.shape[0]}")
            return dataset
        
        except Exception as e:
            log.error(f"Failed to load NumPy data: {str(e)}")
            raise
    
    def load_pickle_data(self, data_path: str) -> ECGDataset:
        """
        Load ECG data from pickle file.
        
        Args:
            data_path: Path to .pkl file
            
        Returns:
            ECGDataset object
        """
        try:
            with open(data_path, 'rb') as f:
                dataset = pickle.load(f)
            
            log.info(f"Loaded pickle data from {data_path}")
            return dataset
        
        except Exception as e:
            log.error(f"Failed to load pickle data: {str(e)}")
            raise
    
    def save_pickle_data(self, dataset: ECGDataset, save_path: str):
        """
        Save ECG dataset to pickle file.
        
        Args:
            dataset: ECGDataset object
            save_path: Path to save .pkl file
        """
        try:
            with open(save_path, 'wb') as f:
                pickle.dump(dataset, f)
            log.info(f"Saved dataset to {save_path}")
        except Exception as e:
            log.error(f"Failed to save pickle data: {str(e)}")
            raise
    
    def load_ptb_xl_data(
        self,
        ptb_xl_path: str,
        test_size: float = 0.2,
        random_seed: int = 42,
        max_samples: int = None
    ) -> ECGDataset:
        """
        Load data from PTB-XL dataset.
        
        Requires: pip install wfdb
        
        Args:
            ptb_xl_path: Path to PTB-XL dataset directory
            test_size: Fraction for test set
            random_seed: Random seed
            max_samples: Maximum number of samples to load
            
        Returns:
            ECGDataset object
        """
        try:
            import wfdb
            
            log.info("Loading PTB-XL dataset...")
            
            ptb_path = Path(ptb_xl_path)
            records = []
            
            # Scan for ECG records
            for record_file in sorted(ptb_path.glob("**/s*.dat")):
                record_name = str(record_file)[:-4]  # Remove extension
                try:
                    record = wfdb.rdrecord(record_name)
                    records.append(record.p_signal)
                    
                    if max_samples and len(records) >= max_samples:
                        break
                except Exception as e:
                    log.warning(f"Failed to load record {record_name}: {str(e)}")
                    continue
            
            if not records:
                raise ValueError("No records loaded from PTB-XL dataset")
            
            # Convert to array
            # Pad/truncate to same length
            lengths = [r.shape[0] for r in records]
            target_length = np.median(lengths).astype(int)
            
            data = []
            for record in records:
                if record.shape[0] > target_length:
                    trimmed = record[:target_length]
                else:
                    padded = np.pad(record, ((0, target_length - record.shape[0]), (0, 0)))
                    trimmed = padded
                data.append(trimmed)
            
            data = np.array(data)  # (n_samples, n_timepoints, n_leads)
            data = np.transpose(data, (0, 2, 1))  # (n_samples, n_leads, n_timepoints)
            
            log.info(f"Loaded {data.shape[0]} records from PTB-XL")
            
            # Split data
            n_samples = data.shape[0]
            n_test = int(n_samples * test_size)
            
            np.random.seed(random_seed)
            indices = np.random.permutation(n_samples)
            
            test_indices = indices[:n_test]
            train_indices = indices[n_test:]
            
            # First 3 leads as input
            X_train = data[train_indices, :3, :]
            y_train = data[train_indices, :, :]
            X_test = data[test_indices, :3, :]
            y_test = data[test_indices, :, :]
            
            dataset = ECGDataset(
                X_train=X_train,
                y_train=y_train,
                X_test=X_test,
                y_test=y_test,
                lead_names=[f"Lead_{i}" for i in range(data.shape[1])],
                sampling_rate=self.sampling_rate,
                metadata={"source": "ptb_xl", "path": ptb_xl_path}
            )
            
            return dataset
        
        except ImportError:
            log.error("wfdb library not installed. Install with: pip install wfdb")
            raise
        except Exception as e:
            log.error(f"Failed to load PTB-XL data: {str(e)}")
            raise
    
    def create_synthetic_data(
        self,
        n_samples: int = 100,
        n_leads: int = 12,
        duration: float = 10.0,
        heart_rate: int = 70,
        noise_level: float = 0.1,
        test_size: float = 0.2,
        random_seed: int = 42
    ) -> ECGDataset:
        """
        Create synthetic ECG data for testing.
        
        Args:
            n_samples: Number of samples
            n_leads: Number of leads
            duration: Duration in seconds
            heart_rate: Heart rate in BPM
            noise_level: Noise standard deviation
            test_size: Test set fraction
            random_seed: Random seed
            
        Returns:
            ECGDataset object with synthetic data
        """
        np.random.seed(random_seed)
        
        n_timepoints = int(self.sampling_rate * duration)
        t = np.linspace(0, duration, n_timepoints)
        
        # Generate synthetic ECG signals
        data = []
        for _ in range(n_samples):
            leads = []
            for lead_idx in range(n_leads):
                # Simple sinusoidal ECG approximation
                heart_rate_hz = heart_rate / 60.0
                base_signal = (
                    np.sin(2 * np.pi * heart_rate_hz * t) +
                    0.5 * np.sin(4 * np.pi * heart_rate_hz * t) +
                    0.3 * np.cos(6 * np.pi * heart_rate_hz * t)
                )
                
                # Add lead-specific variation
                signal = base_signal * (1 + 0.1 * lead_idx)
                
                # Add noise
                signal += np.random.normal(0, noise_level, len(signal))
                
                leads.append(signal)
            
            data.append(np.array(leads))
        
        data = np.array(data)  # (n_samples, n_leads, n_timepoints)
        
        # Split
        n_test = int(n_samples * test_size)
        X_train = data[:-n_test, :3, :]
        y_train = data[:-n_test, :, :]
        X_test = data[-n_test:, :3, :]
        y_test = data[-n_test:, :, :]
        
        dataset = ECGDataset(
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
            lead_names=[f"Lead_{i}" for i in range(n_leads)],
            sampling_rate=self.sampling_rate,
            metadata={"source": "synthetic", "heart_rate": heart_rate}
        )
        
        log.info(f"Created synthetic dataset with {n_samples} samples, {n_leads} leads")
        return dataset
    
    def get_dataset_statistics(self, dataset: ECGDataset) -> Dict:
        """
        Compute dataset statistics.
        
        Args:
            dataset: ECGDataset object
            
        Returns:
            Dictionary with statistics
        """
        stats = {
            "n_train_samples": dataset.X_train.shape[0],
            "n_test_samples": dataset.X_test.shape[0],
            "n_leads": dataset.X_train.shape[1],
            "n_timepoints": dataset.X_train.shape[2],
            "X_train_mean": float(np.mean(dataset.X_train)),
            "X_train_std": float(np.std(dataset.X_train)),
            "y_train_mean": float(np.mean(dataset.y_train)),
            "y_train_std": float(np.std(dataset.y_train)),
        }
        return stats