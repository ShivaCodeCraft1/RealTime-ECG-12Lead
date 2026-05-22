"""
Comprehensive evaluation module for ECG reconstruction models.
Computes metrics, generates confusion matrices, and statistical analysis.
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (mean_squared_error, mean_absolute_error, 
                             r2_score, mean_absolute_percentage_error)
import seaborn as sns
from pathlib import Path
from typing import Dict, Tuple, Optional
import json
from datetime import datetime

from config import Config
from logger import Logger


class ModelEvaluator:
    """
    Evaluates Ridge Regression model performance on ECG reconstruction tasks.
    """
    
    def __init__(self, config: Config = None, logger: Logger = None):
        """Initialize evaluator with configuration and logger."""
        self.config = config or Config()
        self.logger = logger or Logger(__name__)
        self.metrics = {}
        
    def calculate_metrics(self, 
                         y_true: np.ndarray, 
                         y_pred: np.ndarray) -> Dict[str, float]:
        """
        Calculate comprehensive evaluation metrics.
        
        Args:
            y_true: Ground truth ECG signals
            y_pred: Model predictions
            
        Returns:
            Dictionary of metrics
        """
        try:
            mse = mean_squared_error(y_true, y_pred)
            rmse = np.sqrt(mse)
            mae = mean_absolute_error(y_true, y_pred)
            mape = mean_absolute_percentage_error(y_true, y_pred)
            r2 = r2_score(y_true, y_pred)
            
            # Signal-to-Noise Ratio (SNR)
            signal_power = np.mean(y_true ** 2)
            noise_power = np.mean((y_true - y_pred) ** 2)
            snr = 10 * np.log10(signal_power / (noise_power + 1e-10))
            
            metrics = {
                'MSE': float(mse),
                'RMSE': float(rmse),
                'MAE': float(mae),
                'MAPE': float(mape),
                'R2': float(r2),
                'SNR_dB': float(snr)
            }
            
            self.metrics = metrics
            self.logger.info(f"Metrics calculated: {metrics}")
            return metrics
            
        except Exception as e:
            self.logger.error(f"Error calculating metrics: {str(e)}")
            raise
    
    def evaluate_per_lead(self, 
                         y_true: np.ndarray, 
                         y_pred: np.ndarray,
                         lead_names: list = None) -> Dict:
        """
        Evaluate performance for each ECG lead separately.
        
        Args:
            y_true: Ground truth signals (n_samples, n_leads)
            y_pred: Predictions (n_samples, n_leads)
            lead_names: Names of leads (default: I, II, III, etc.)
            
        Returns:
            Per-lead metrics dictionary
        """
        if lead_names is None:
            lead_names = [f"Lead_{i}" for i in range(y_true.shape[1])]
        
        per_lead_metrics = {}
        
        for i, lead_name in enumerate(lead_names):
            metrics = self.calculate_metrics(y_true[:, i], y_pred[:, i])
            per_lead_metrics[lead_name] = metrics
            self.logger.info(f"{lead_name} - RMSE: {metrics['RMSE']:.4f}, R²: {metrics['R2']:.4f}")
        
        return per_lead_metrics
    
    def save_metrics(self, filepath: str, metrics: Dict = None):
        """Save metrics to JSON file."""
        metrics = metrics or self.metrics
        try:
            with open(filepath, 'w') as f:
                json.dump(metrics, f, indent=4)
            self.logger.info(f"Metrics saved to {filepath}")
        except Exception as e:
            self.logger.error(f"Error saving metrics: {str(e)}")
    
    def generate_evaluation_report(self, 
                                  y_true: np.ndarray, 
                                  y_pred: np.ndarray,
                                  output_dir: str = None) -> str:
        """
        Generate comprehensive evaluation report.
        
        Args:
            y_true: Ground truth data
            y_pred: Predictions
            output_dir: Directory to save report
            
        Returns:
            Report as string
        """
        output_dir = output_dir or self.config.results_dir
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        
        metrics = self.calculate_metrics(y_true, y_pred)
        
        report = f"""
╔════════════════════════════════════════════════════════════════╗
║        ECG RECONSTRUCTION MODEL EVALUATION REPORT             ║
║                    {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}                       ║
╚════════════════════════════════════════════════════════════════╝

📊 OVERALL PERFORMANCE METRICS:
───────────────────────────────────────────────────────────────
  • Mean Squared Error (MSE):     {metrics['MSE']:.6f}
  • Root Mean Squared Error:      {metrics['RMSE']:.6f}
  • Mean Absolute Error:          {metrics['MAE']:.6f}
  • Mean Absolute % Error:        {metrics['MAPE']:.4f}%
  • R² Score:                     {metrics['R2']:.6f}
  • Signal-to-Noise Ratio:        {metrics['SNR_dB']:.2f} dB

📈 INTERPRETATION:
───────────────────────────────────────────────────────────────
  • R² = {metrics['R2']:.4f}: {'Excellent' if metrics['R2'] > 0.9 else 'Good' if metrics['R2'] > 0.7 else 'Fair'} model fit
  • RMSE = {metrics['RMSE']:.6f}: Average prediction error magnitude
  • SNR = {metrics['SNR_dB']:.2f} dB: {'Strong' if metrics['SNR_dB'] > 10 else 'Moderate'} signal quality

═══════════════════════════════════════════════════════════════
"""
        
        # Save report
        report_path = Path(output_dir) / f"evaluation_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
        with open(report_path, 'w') as f:
            f.write(report)
        
        self.logger.info(f"Evaluation report saved to {report_path}")
        print(report)
        return report