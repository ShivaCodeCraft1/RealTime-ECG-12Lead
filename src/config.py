"""
Configuration Module

Central configuration for ECG reconstruction project.
Contains all hyperparameters, paths, and constants.

Author: ShivaCodeCraft1Build
Date: 2026-05-17
"""

from pathlib import Path
from typing import Dict, List, Tuple
from dataclasses import dataclass, field


@dataclass
class FilterConfig:
    """Configuration for signal filtering."""
    
    # Butterworth filter parameters
    lowcut: float = 0.5  # Hz
    highcut: float = 100.0  # Hz
    order: int = 5
    
    # Alternative: IIR filter type
    filter_type: str = "butterworth"  # "butterworth", "chebyshev1", "chebyshev2"


@dataclass
class PreprocessingConfig:
    """Configuration for preprocessing pipeline."""
    
    sampling_rate: int = 500  # Hz
    signal_duration: float = 10.0  # seconds
    n_samples: int = field(default=5000)  # Will be calculated
    normalize: bool = True
    remove_outliers: bool = True
    outlier_threshold: float = 3.0  # Standard deviations
    filter_config: FilterConfig = field(default_factory=FilterConfig)
    
    def __post_init__(self):
        """Calculate derived parameters."""
        self.n_samples = int(self.sampling_rate * self.signal_duration)


@dataclass
class ModelConfig:
    """Configuration for Ridge Regression model."""
    
    alpha: float = 1.0  # Regularization strength
    solver: str = "auto"  # "auto", "svd", "cholesky", "lsqr", "saga"
    max_iter: int = 1000
    tol: float = 1e-4
    normalize: bool = False
    random_state: int = 42


@dataclass
class TrainingConfig:
    """Configuration for training pipeline."""
    
    epochs: int = 100
    batch_size: int = 32
    validation_split: float = 0.2
    early_stopping_patience: int = 10
    learning_rate: float = 0.001
    model_config: ModelConfig = field(default_factory=ModelConfig)
    preprocessing_config: PreprocessingConfig = field(default_factory=PreprocessingConfig)


@dataclass
class EvaluationConfig:
    """Configuration for evaluation metrics."""
    
    metrics: List[str] = field(default_factory=lambda: ["pearson_r", "rmse", "mae", "mape"])
    pearson_threshold: float = 0.95  # Clinical acceptance threshold
    rmse_threshold: float = 0.1  # mV
    plot_leads: List[int] = field(default_factory=lambda: [0, 1, 2, 3, 4, 5])
    figsize: Tuple[int, int] = (16, 10)
    dpi: int = 150


@dataclass
class DataConfig:
    """Configuration for data handling."""
    
    # Lead names
    input_leads: List[str] = field(default_factory=lambda: ["I", "II", "V2"])
    output_leads: List[str] = field(default_factory=lambda: [
        "I", "II", "III", "aVR", "aVL", "aVF",
        "V1", "V2", "V3", "V4", "V5", "V6"
    ])
    
    # Dataset
    test_size: float = 0.2
    random_seed: int = 42


@dataclass
class PathConfig:
    """Configuration for directory paths."""
    
    # Base paths
    project_root: Path = Path(".")
    data_root: Path = field(default_factory=lambda: Path("data"))
    
    # Data subdirectories
    raw_data: Path = field(default_factory=lambda: Path("data/raw"))
    processed_data: Path = field(default_factory=lambda: Path("data/processed"))
    models_dir: Path = field(default_factory=lambda: Path("data/models"))
    results_dir: Path = field(default_factory=lambda: Path("data/results"))
    logs_dir: Path = field(default_factory=lambda: Path("logs"))
    
    # Filenames
    train_data_file: str = "train_set.pkl"
    test_data_file: str = "test_set.pkl"
    model_file: str = "ecg_ridge_model.pkl"
    scaler_file: str = "scaler.pkl"
    filter_file: str = "filter_coefficients.pkl"
    
    def __post_init__(self):
        """Create directories if they don't exist."""
        for path_attr in ["data_root", "raw_data", "processed_data", "models_dir", "results_dir", "logs_dir"]:
            path = getattr(self, path_attr)
            if not isinstance(path, Path):
                path = Path(path)
            path.mkdir(parents=True, exist_ok=True)


# ============================================================================
# Default Configuration Instance
# ============================================================================

class Config:
    """Master configuration class combining all sub-configurations."""
    
    def __init__(self):
        self.filter = FilterConfig()
        self.preprocessing = PreprocessingConfig()
        self.model = ModelConfig()
        self.training = TrainingConfig()
        self.evaluation = EvaluationConfig()
        self.data = DataConfig()
        self.paths = PathConfig()
    
    def to_dict(self) -> Dict:
        """Convert configuration to dictionary."""
        return {
            "filter": self.filter.__dict__,
            "preprocessing": self.preprocessing.__dict__,
            "model": self.model.__dict__,
            "training": self.training.__dict__,
            "evaluation": self.evaluation.__dict__,
            "data": self.data.__dict__,
            "paths": {k: str(v) for k, v in self.paths.__dict__.items()},
        }
    
    def __repr__(self) -> str:
        """String representation of configuration."""
        config_dict = self.to_dict()
        return f"Config({config_dict})"


# ============================================================================
# Global Configuration Instance
# ============================================================================

CONFIG = Config()


# ============================================================================
# ECG Lead Mapping
# ============================================================================

# Standard 12-lead ECG naming
LEAD_NAMES = [
    "I",      # 0  - Left arm
    "II",     # 1  - Left leg
    "III",    # 2  - Computed from I and II
    "aVR",    # 3  - Augmented right arm
    "aVL",    # 4  - Augmented left arm
    "aVF",    # 5  - Augmented left leg
    "V1",     # 6  - 4th intercostal space, right sternal border
    "V2",     # 7  - 4th intercostal space, left sternal border
    "V3",     # 8  - Between V2 and V4
    "V4",     # 9  - 5th intercostal space, midclavicular line
    "V5",     # 10 - 5th intercostal space, anterior axillary line
    "V6",     # 11 - 5th intercostal space, midaxillary line
]

# Einthoven's triangle relationships
EINTHOVEN_RELATIONSHIPS = {
    "III": ["II", "I"],
    "aVR": ["I", "II"],
    "aVL": ["I", "II"],
    "aVF": ["I", "II"],
}

# Precordial leads (chest leads)
PRECORDIAL_LEADS = ["V1", "V2", "V3", "V4", "V5", "V6"]

# Limb leads
LIMB_LEADS = ["I", "II", "III", "aVR", "aVL", "aVF"]

# Standard sampling rates (Hz)
STANDARD_SAMPLING_RATES = {
    "ptb_xl": 500,
    "mit_bih": 360,
    "ludb": 500,
    "physionet": 500,
}