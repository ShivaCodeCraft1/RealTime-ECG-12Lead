"""
Visualization module for ECG signals and model results.
Creates plots for signals, predictions, and performance analysis.
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import warnings

from config import Config
from logger import Logger

warnings.filterwarnings('ignore')


class ECGVisualizer:
    """
    Handles visualization of ECG signals and reconstruction results.
    """
    
    def __init__(self, config: Config = None, logger: Logger = None):
        """Initialize visualizer."""
        self.config = config or Config()
        self.logger = logger or Logger(__name__)
        sns.set_style("whitegrid")
        plt.rcParams['figure.figsize'] = (14, 8)
        
    def plot_ecg_signal(self, 
                       signal: np.ndarray, 
                       title: str = "ECG Signal",
                       lead_names: list = None,
                       filepath: str = None) -> str:
        """
        Plot multi-lead ECG signal.
        
        Args:
            signal: ECG signal (n_samples, n_leads)
            title: Plot title
            lead_names: Names of each lead
            filepath: Path to save figure
            
        Returns:
            Filepath if saved
        """
        try:
            if signal.ndim == 1:
                signal = signal.reshape(-1, 1)
            
            n_leads = signal.shape[1]
            if lead_names is None:
                lead_names = [f"Lead {i+1}" for i in range(n_leads)]
            
            fig, axes = plt.subplots(n_leads, 1, figsize=(14, 3*n_leads), sharex=True)
            if n_leads == 1:
                axes = [axes]
            
            for i, ax in enumerate(axes):
                ax.plot(signal[:, i], linewidth=1.5, color='steelblue')
                ax.set_ylabel(lead_names[i], fontsize=11, fontweight='bold')
                ax.grid(True, alpha=0.3)
            
            axes[-1].set_xlabel('Sample Index', fontsize=11, fontweight='bold')
            fig.suptitle(title, fontsize=14, fontweight='bold', y=0.995)
            plt.tight_layout()
            
            if filepath:
                Path(filepath).parent.mkdir(parents=True, exist_ok=True)
                plt.savefig(filepath, dpi=300, bbox_inches='tight')
                self.logger.info(f"Plot saved: {filepath}")
                return filepath
            else:
                plt.show()
                return None
                
        except Exception as e:
            self.logger.error(f"Error plotting ECG signal: {str(e)}")
            raise
    
    def plot_prediction_comparison(self,
                                   y_true: np.ndarray,
                                   y_pred: np.ndarray,
                                   lead_idx: int = 0,
                                   title: str = "ECG Reconstruction: True vs Predicted",
                                   filepath: str = None) -> str:
        """
        Compare true and predicted signals.
        
        Args:
            y_true: Ground truth signal
            y_pred: Model predictions
            lead_idx: Which lead to plot
            title: Plot title
            filepath: Path to save figure
            
        Returns:
            Filepath if saved
        """
        try:
            fig, ax = plt.subplots(figsize=(14, 6))
            
            time_samples = np.arange(len(y_true[:, lead_idx]))
            ax.plot(time_samples, y_true[:, lead_idx], 'b-', linewidth=2, 
                   label='Ground Truth', alpha=0.8)
            ax.plot(time_samples, y_pred[:, lead_idx], 'r--', linewidth=2, 
                   label='Prediction', alpha=0.8)
            
            # Fill error region
            error = np.abs(y_true[:, lead_idx] - y_pred[:, lead_idx])
            ax.fill_between(time_samples, 0, error, alpha=0.2, color='orange', label='Absolute Error')
            
            ax.set_xlabel('Sample Index', fontsize=12, fontweight='bold')
            ax.set_ylabel('Amplitude (mV)', fontsize=12, fontweight='bold')
            ax.set_title(title, fontsize=13, fontweight='bold')
            ax.legend(loc='best', fontsize=11)
            ax.grid(True, alpha=0.3)
            
            plt.tight_layout()
            
            if filepath:
                Path(filepath).parent.mkdir(parents=True, exist_ok=True)
                plt.savefig(filepath, dpi=300, bbox_inches='tight')
                self.logger.info(f"Comparison plot saved: {filepath}")
                return filepath
            else:
                plt.show()
                return None
                
        except Exception as e:
            self.logger.error(f"Error creating comparison plot: {str(e)}")
            raise
    
    def plot_residuals(self,
                      y_true: np.ndarray,
                      y_pred: np.ndarray,
                      lead_names: list = None,
                      filepath: str = None) -> str:
        """
        Plot residuals for each lead.
        
        Args:
            y_true: Ground truth
            y_pred: Predictions
            lead_names: Lead names
            filepath: Save path
            
        Returns:
            Filepath if saved
        """
        try:
            n_leads = y_true.shape[1]
            if lead_names is None:
                lead_names = [f"Lead {i+1}" for i in range(n_leads)]
            
            residuals = y_true - y_pred
            
            fig, axes = plt.subplots(n_leads, 2, figsize=(14, 3*n_leads))
            if n_leads == 1:
                axes = axes.reshape(1, -1)
            
            for i in range(n_leads):
                # Residuals over time
                axes[i, 0].plot(residuals[:, i], linewidth=1, color='darkred', alpha=0.7)
                axes[i, 0].axhline(y=0, color='k', linestyle='--', alpha=0.5)
                axes[i, 0].set_ylabel(f'{lead_names[i]}\nResidual', fontsize=10, fontweight='bold')
                axes[i, 0].grid(True, alpha=0.3)
                
                # Residuals histogram
                axes[i, 1].hist(residuals[:, i], bins=50, color='darkred', alpha=0.7, edgecolor='black')
                axes[i, 1].set_ylabel('Frequency', fontsize=10, fontweight='bold')
                axes[i, 1].grid(True, alpha=0.3, axis='y')
            
            axes[-1, 0].set_xlabel('Sample Index', fontsize=11, fontweight='bold')
            axes[-1, 1].set_xlabel('Residual Value', fontsize=11, fontweight='bold')
            fig.suptitle('Residual Analysis', fontsize=14, fontweight='bold')
            plt.tight_layout()
            
            if filepath:
                Path(filepath).parent.mkdir(parents=True, exist_ok=True)
                plt.savefig(filepath, dpi=300, bbox_inches='tight')
                self.logger.info(f"Residual plot saved: {filepath}")
                return filepath
            else:
                plt.show()
                return None
                
        except Exception as e:
            self.logger.error(f"Error plotting residuals: {str(e)}")
            raise
    
    def plot_metrics_heatmap(self,
                            per_lead_metrics: Dict,
                            filepath: str = None) -> str:
        """
        Create heatmap of metrics across leads.
        
        Args:
            per_lead_metrics: Dictionary of metrics per lead
            filepath: Save path
            
        Returns:
            Filepath if saved
        """
        try:
            # Extract metrics into matrix
            leads = list(per_lead_metrics.keys())
            metric_names = list(per_lead_metrics[leads[0]].keys())
            
            data_matrix = np.array([
                [per_lead_metrics[lead][metric] for metric in metric_names]
                for lead in leads
            ])
            
            fig, ax = plt.subplots(figsize=(10, 6))
            sns.heatmap(data_matrix, annot=True, fmt='.3f', cmap='RdYlGn_r',
                       xticklabels=metric_names, yticklabels=leads,
                       cbar_kws={'label': 'Metric Value'}, ax=ax)
            
            ax.set_title('Performance Metrics Heatmap Across Leads', 
                        fontsize=13, fontweight='bold')
            plt.tight_layout()
            
            if filepath:
                Path(filepath).parent.mkdir(parents=True, exist_ok=True)
                plt.savefig(filepath, dpi=300, bbox_inches='tight')
                self.logger.info(f"Heatmap saved: {filepath}")
                return filepath
            else:
                plt.show()
                return None
                
        except Exception as e:
            self.logger.error(f"Error creating heatmap: {str(e)}")
            raise