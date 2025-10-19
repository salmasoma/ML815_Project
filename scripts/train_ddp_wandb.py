#!/usr/bin/env python3
"""
Hierarchical GAT training with distributed data parallel and wandb logging.
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..', 'NeuroPath', 'src'))

import warnings

# Filter warnings before importing torch/geometric libraries
warnings.filterwarnings("ignore", category=UserWarning, module=r"torch_geometric\.warnings")
warnings.filterwarnings("ignore", category=UserWarning, module=r"pydantic")
warnings.filterwarnings("ignore", message=".*UnsupportedFieldAttributeWarning.*")
warnings.filterwarnings("ignore", message=".*'repr' attribute.*")
warnings.filterwarnings("ignore", message=".*'frozen' attribute.*")
warnings.filterwarnings("ignore", message=".*No device id is provided.*")
warnings.filterwarnings("ignore", message=".*using GPU .* as device used by this process is currently unknown.*")

import argparse
import random
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler
from torch.utils.data import DataLoader, Dataset
import yaml
import pickle
from torch_geometric.data import Data, Batch
from torch_geometric.nn import GATv2Conv, global_mean_pool, global_max_pool, global_add_pool
from tqdm import tqdm
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix, f1_score
from collections import Counter
import json

# Wandb imports
try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False
    print("Warning: wandb not available. Install with: pip install wandb")

# GPU monitoring
try:
    import pynvml
    pynvml.nvmlInit()
    NVML_AVAILABLE = True
except:
    NVML_AVAILABLE = False
    print("Warning: pynvml not available. GPU monitoring will be limited. Install with: pip install nvidia-ml-py3")

# Pandas for local logging
try:
    import pandas as pd
    PANDAS_AVAILABLE = True
except ImportError:
    PANDAS_AVAILABLE = False
    print("Warning: pandas not available. Install with: pip install pandas")

import csv
from collections import deque

CLASS_NAMES = ["CTL", "Preclinical", "MCI", "AD", "VaD"]

# ==================== METRICS LOGGER ====================
class MetricsLogger:
    """
    Local logger for all training metrics.
    Saves batch-level and epoch-level metrics to CSV files.
    """
    
    def __init__(self, output_dir, rank=0):
        self.output_dir = output_dir
        self.rank = rank
        self.is_main = (rank == 0)
        
        if self.is_main:
            os.makedirs(output_dir, exist_ok=True)
            
            # Batch-level metrics file
            self.batch_log_file = os.path.join(output_dir, 'batch_metrics.csv')
            self.batch_log = open(self.batch_log_file, 'w', newline='')
            self.batch_writer = csv.writer(self.batch_log)
            self.batch_writer.writerow([
                'epoch', 'batch_idx', 'step', 'loss', 'batch_time_sec',
                'throughput_samples_per_sec', 'goodput_progress_per_sec',
                'statistical_efficiency', 'batch_success_rate',
                'learning_rate', 'gpu_0_util_pct', 'gpu_1_util_pct',
                'gpu_0_mem_gb', 'gpu_1_mem_gb', 'timestamp'
            ])
            
            # Epoch-level metrics file
            self.epoch_log_file = os.path.join(output_dir, 'epoch_metrics.csv')
            self.epoch_log = open(self.epoch_log_file, 'w', newline='')
            self.epoch_writer = csv.writer(self.epoch_log)
            self.epoch_writer.writerow([
                'epoch', 'train_loss', 'train_accuracy', 'train_balanced_acc', 'train_f1',
                'val_loss', 'val_accuracy', 'val_balanced_acc', 'val_f1',
                'train_throughput_samples_per_sec', 'train_goodput_progress_per_sec', 'train_statistical_efficiency',
                'val_throughput_samples_per_sec', 'epoch_time_sec', 'val_time_sec',
                'gpu_0_avg_util', 'gpu_1_avg_util', 'gpu_0_avg_mem', 'gpu_1_avg_mem',
                'timestamp'
            ])
            
            print(f"Metrics logging initialized:")
            print(f"  Batch metrics: {self.batch_log_file}")
            print(f"  Epoch metrics: {self.epoch_log_file}")
    
    def log_batch(self, epoch, batch_idx, step, metrics, gpu_stats=None):
        """Log batch-level metrics."""
        if not self.is_main:
            return
        
        timestamp = time.strftime('%Y-%m-%d %H:%M:%S')
        
        gpu_0_util = gpu_stats.get('hardware/gpu_0/utilization_percent', 0) if gpu_stats else 0
        gpu_1_util = gpu_stats.get('hardware/gpu_1/utilization_percent', 0) if gpu_stats else 0
        gpu_0_mem = gpu_stats.get('hardware/gpu_0/memory_allocated_gb', 0) if gpu_stats else 0
        gpu_1_mem = gpu_stats.get('hardware/gpu_1/memory_allocated_gb', 0) if gpu_stats else 0
        
        self.batch_writer.writerow([
            epoch, batch_idx, step,
            metrics.get('loss', 0),
            metrics.get('batch_time', 0),
            metrics.get('throughput', 0),
            metrics.get('goodput', 0),
            metrics.get('statistical_efficiency', 0),
            metrics.get('batch_success_rate', 0),
            metrics.get('learning_rate', 0),
            gpu_0_util, gpu_1_util,
            gpu_0_mem, gpu_1_mem,
            timestamp
        ])
        self.batch_log.flush()
    
    def log_epoch(self, epoch, train_metrics, val_metrics, gpu_stats=None):
        """Log epoch-level metrics."""
        if not self.is_main:
            return
        
        timestamp = time.strftime('%Y-%m-%d %H:%M:%S')
        
        gpu_0_util = gpu_stats.get('hardware/gpu_0/utilization_percent', 0) if gpu_stats else 0
        gpu_1_util = gpu_stats.get('hardware/gpu_1/utilization_percent', 0) if gpu_stats else 0
        gpu_0_mem = gpu_stats.get('hardware/gpu_0/memory_allocated_gb', 0) if gpu_stats else 0
        gpu_1_mem = gpu_stats.get('hardware/gpu_1/memory_allocated_gb', 0) if gpu_stats else 0
        
        self.epoch_writer.writerow([
            epoch,
            train_metrics.get('loss', 0),
            train_metrics.get('accuracy', 0),
            train_metrics.get('balanced_accuracy', 0),
            train_metrics.get('f1_score', 0),
            val_metrics.get('loss', 0),
            val_metrics.get('accuracy', 0),
            val_metrics.get('balanced_accuracy', 0),
            val_metrics.get('f1_score', 0),
            train_metrics.get('throughput', 0),
            train_metrics.get('goodput', 0),
            train_metrics.get('statistical_efficiency', 0),
            val_metrics.get('throughput', 0),
            train_metrics.get('epoch_time', 0),
            val_metrics.get('eval_time', 0),
            gpu_0_util, gpu_1_util,
            gpu_0_mem, gpu_1_mem,
            timestamp
        ])
        self.epoch_log.flush()
    
    def close(self):
        """Close log files."""
        if self.is_main:
            self.batch_log.close()
            self.epoch_log.close()
            print(f"\nMetrics logs saved:")
            print(f"  {self.batch_log_file}")
            print(f"  {self.epoch_log_file}")

# ==================== STATISTICAL EFFICIENCY TRACKER ====================
class StatisticalEfficiencyTracker:
    """
    Track statistical efficiency based on loss improvement per epoch.
    Statistical Efficiency = |Δloss| / (1 × batch_size) = |Δloss| / batch_size
    Goodput = Throughput × Statistical Efficiency
    """
    
    def __init__(self, window_size=10, batch_size=32, normalize=True):
        """
        Args:
            window_size: Number of recent values to keep for smoothing (not used in formula)
            batch_size: Mini-batch size for normalization
            normalize: Whether to normalize efficiency to [0, 1] range
        """
        self.window_size = window_size
        self.batch_size = batch_size
        self.normalize = normalize
        self.loss_history = deque(maxlen=window_size)
        self.raw_efficiency_history = deque(maxlen=window_size)
        self.previous_loss = None
        self.max_efficiency_seen = 1e-10  # For normalization, avoid division by zero
    
    def update(self, current_loss):
        """
        Update tracker with current loss and return efficiency ratio.
        Formula: Statistical Efficiency = |Δloss| / batch_size (window_size = 1 for epoch differences)
        Then normalized to [0, 1] by dividing by max seen value if normalize=True.
        """
        if self.previous_loss is None:
            self.previous_loss = current_loss
            return 0.0
        
        # Statistical efficiency = |Δloss| / batch_size (window_size = 1 for epoch differences)
        loss_change = abs(self.previous_loss - current_loss)
        raw_efficiency = loss_change / self.batch_size
        
        # Track max for normalization
        if raw_efficiency > self.max_efficiency_seen:
            self.max_efficiency_seen = raw_efficiency
        
        if self.normalize:
            # Normalize to [0, 1] range
            normalized_efficiency = raw_efficiency / self.max_efficiency_seen if self.max_efficiency_seen > 0 else 0.0
            normalized_efficiency = min(normalized_efficiency, 1.0)
            efficiency_to_return = normalized_efficiency
        else:
            efficiency_to_return = raw_efficiency
        
        # Store both raw and normalized
        self.raw_efficiency_history.append(raw_efficiency)
        self.loss_history.append(efficiency_to_return)
        
        # Update previous loss
        self.previous_loss = current_loss
        
        return efficiency_to_return
    
    def get_smoothed_efficiency(self):
        """Return smoothed efficiency over window."""
        if len(self.loss_history) == 0:
            return 0.0
        
        return sum(self.loss_history) / len(self.loss_history)
    
    def reset(self):
        """Reset the tracker."""
        self.loss_history.clear()
        self.raw_efficiency_history.clear()
        self.previous_loss = None
        self.max_efficiency_seen = 1e-10

# ==================== GPU MONITORING ====================
class GPUMonitor:
    """Monitor GPU utilization and memory for each GPU."""
    
    def __init__(self, device_ids):
        self.device_ids = device_ids
        self.handles = []
        
        if NVML_AVAILABLE:
            # Try to reinitialize NVML in case DDP interfered with it
            try:
                pynvml.nvmlInit()
            except Exception as e:
                pass
            
            for device_id in device_ids:
                try:
                    handle = pynvml.nvmlDeviceGetHandleByIndex(device_id)
                    self.handles.append(handle)
                    print(f"GPU {device_id} monitoring initialized")
                except Exception as e:
                    print(f"GPU {device_id} monitoring failed: {e}")
                    self.handles.append(None)
        else:
            for device_id in device_ids:
                self.handles.append(None)
    
    def get_stats(self, gpu_id_mapping=None):
        """Get GPU stats for all monitored devices."""
        stats = {}
        
        if len(self.device_ids) == 0:
            return stats
        
        for idx, (device_id, handle) in enumerate(zip(self.device_ids, self.handles)):
            # Use mapping if provided, otherwise use original device_id
            logical_id = gpu_id_mapping.get(device_id, device_id) if gpu_id_mapping else device_id
            prefix = f"hardware/gpu_{logical_id}"
            
            # PyTorch memory stats (always available)
            try:
                allocated = torch.cuda.memory_allocated(device_id) / 1024**3  # GB
                reserved = torch.cuda.memory_reserved(device_id) / 1024**3  # GB
                max_allocated = torch.cuda.max_memory_allocated(device_id) / 1024**3  # GB
                
                stats[f"{prefix}/memory_allocated_gb"] = allocated
                stats[f"{prefix}/memory_reserved_gb"] = reserved
                stats[f"{prefix}/memory_max_allocated_gb"] = max_allocated
            except Exception as e:
                pass
            
            # NVML stats (if available)
            if NVML_AVAILABLE and handle is not None:
                try:
                    # GPU utilization
                    util = pynvml.nvmlDeviceGetUtilizationRates(handle)
                    stats[f"{prefix}/utilization_percent"] = util.gpu
                    stats[f"{prefix}/memory_utilization_percent"] = util.memory
                    
                    # Temperature
                    temp = pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)
                    stats[f"{prefix}/temperature_celsius"] = temp
                    
                    # Power
                    power = pynvml.nvmlDeviceGetPowerUsage(handle) / 1000.0  # Convert to watts
                    stats[f"{prefix}/power_watts"] = power
                    
                    # Memory info
                    mem_info = pynvml.nvmlDeviceGetMemoryInfo(handle)
                    stats[f"{prefix}/memory_used_gb"] = mem_info.used / 1024**3
                    stats[f"{prefix}/memory_total_gb"] = mem_info.total / 1024**3
                    stats[f"{prefix}/memory_free_gb"] = mem_info.free / 1024**3
                except Exception as e:
                    # Silently skip individual stat failures
                    pass
        
        # Aggregate stats across all GPUs
        if len(self.device_ids) > 0:
            try:
                total_allocated = sum([torch.cuda.memory_allocated(d) / 1024**3 for d in self.device_ids])
                total_reserved = sum([torch.cuda.memory_reserved(d) / 1024**3 for d in self.device_ids])
                stats["hardware/total_memory_allocated_gb"] = total_allocated
                stats["hardware/total_memory_reserved_gb"] = total_reserved
                
                if NVML_AVAILABLE:
                    # Use logical IDs for averaging
                    logical_ids = [gpu_id_mapping.get(d, d) for d in self.device_ids] if gpu_id_mapping else self.device_ids
                    avg_util = np.mean([stats.get(f"hardware/gpu_{logical_id}/utilization_percent", 0) for logical_id in logical_ids])
                    stats["hardware/avg_gpu_utilization_percent"] = avg_util
            except Exception as e:
                pass
        
        return stats

# ==================== BALANCED DATASET ====================
class BalancedDataset(Dataset):
    """Dataset with oversampling for minority classes."""
    
    def __init__(self, graphs, labels, metadata, mode='train'):
        self.graphs = graphs
        self.labels = labels
        self.metadata = metadata
        self.mode = mode
        
        if mode == 'train':
            self.indices = self._create_balanced_indices()
        else:
            self.indices = list(range(len(graphs)))
    
    def _create_balanced_indices(self):
        """Oversample ALL classes to match the majority class."""
        label_to_indices = {i: [] for i in range(5)}
        for idx, label in enumerate(self.labels):
            label_to_indices[label].append(idx)
        
        # Find max class size
        max_size = max(len(indices) for indices in label_to_indices.values() if len(indices) > 0)
        
        balanced_indices = []
        for class_id in range(5):
            indices = label_to_indices[class_id]
            if len(indices) == 0:
                continue
            
            # Oversample to max_size
            oversampled = np.random.choice(indices, size=max_size, replace=True)
            balanced_indices.extend(oversampled.tolist())
        
        return balanced_indices
    
    def __len__(self):
        return len(self.indices)
    
    def __getitem__(self, idx):
        real_idx = self.indices[idx]
        graph_data = self.graphs[real_idx]
        
        data = Data(
            x_radiomics=graph_data['x_radiomics'],
            x_anatcl=graph_data['x_anatcl'],
            edge_index=graph_data['edge_index'],
            edge_attr=graph_data['edge_attr'],
            y=graph_data['y'],
            meta=graph_data['meta'],
            num_nodes=graph_data['x_radiomics'].size(0)
        )
        
        return data, self.labels[real_idx]

# ==================== EDGE ENCODER ====================
class EdgeEncoder(nn.Module):
    def __init__(self, edge_feat_dim=128):
        super().__init__()
        self.edge_encoder = nn.Sequential(
            nn.Linear(1, edge_feat_dim),
            nn.LayerNorm(edge_feat_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(edge_feat_dim, edge_feat_dim),
            nn.LayerNorm(edge_feat_dim),
            nn.ReLU()
        )
        
    def forward(self, edge_attr):
        if edge_attr is None:
            return None
        if edge_attr.dim() == 1:
            edge_attr = edge_attr.unsqueeze(1)
        return self.edge_encoder(edge_attr)

# ==================== GRAPH ENCODER ====================
class GraphEncoder(nn.Module):
    def __init__(self, radiomics_dim=107, anatcl_dim=512, hidden_dim=384,
                 num_layers=4, num_heads=6, dropout=0.3, edge_feat_dim=128):
        super().__init__()
        
        self.edge_encoder = EdgeEncoder(edge_feat_dim=edge_feat_dim)
        
        self.feature_proj = nn.Sequential(
            nn.Linear(radiomics_dim + anatcl_dim, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU()
        )
        
        self.gat_layers = nn.ModuleList()
        self.layer_norms = nn.ModuleList()
        
        for i in range(num_layers):
            gat = GATv2Conv(
                in_channels=hidden_dim,
                out_channels=hidden_dim // num_heads,
                heads=num_heads,
                dropout=dropout,
                edge_dim=edge_feat_dim,
                concat=True
            )
            self.gat_layers.append(gat)
            self.layer_norms.append(nn.LayerNorm(hidden_dim))
        
        self.dropout = nn.Dropout(dropout)
        
        self.final_proj = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
    
    def forward(self, x_radiomics, x_anatcl, edge_index, edge_attr, batch):
        x = torch.cat([x_radiomics, x_anatcl], dim=1)
        x = self.feature_proj(x)
        
        edge_features = self.edge_encoder(edge_attr)
        
        for gat, norm in zip(self.gat_layers, self.layer_norms):
            x_new = gat(x, edge_index, edge_attr=edge_features)
            x_new = norm(x_new)
            x_new = F.elu(x_new)
            x_new = self.dropout(x_new)
            x = x + x_new  # Residual
        
        h_mean = global_mean_pool(x, batch)
        h_max = global_max_pool(x, batch)
        h_add = global_add_pool(x, batch)
        
        graph_embedding = torch.cat([h_mean, h_max, h_add], dim=1)
        graph_embedding = self.final_proj(graph_embedding)
        
        return graph_embedding

# ==================== BALANCED DATASET ====================
class BalancedDataset(Dataset):
    """Simple dataset with aggressive oversampling for ALL minority classes."""
    
    def __init__(self, graphs, labels, metadata, mode='train'):
        self.graphs = graphs
        self.labels = labels
        self.metadata = metadata
        self.mode = mode
        
        if mode == 'train':
            self.indices = self._create_balanced_indices()
        else:
            self.indices = list(range(len(graphs)))
    
    def _create_balanced_indices(self):
        """Oversample ALL classes to match the majority class."""
        label_to_indices = {i: [] for i in range(5)}
        for idx, label in enumerate(self.labels):
            label_to_indices[label].append(idx)
        
        # Find max class size
        max_size = max(len(indices) for indices in label_to_indices.values() if len(indices) > 0)
        
        balanced_indices = []
        for class_id in range(5):
            indices = label_to_indices[class_id]
            if len(indices) == 0:
                continue
            
            # Oversample to max_size
            oversampled = np.random.choice(indices, size=max_size, replace=True)
            balanced_indices.extend(oversampled.tolist())
        
        return balanced_indices
    
    def __len__(self):
        return len(self.indices)
    
    def __getitem__(self, idx):
        real_idx = self.indices[idx]
        graph_data = self.graphs[real_idx]
        
        data = Data(
            x_radiomics=graph_data['x_radiomics'],
            x_anatcl=graph_data['x_anatcl'],
            edge_index=graph_data['edge_index'],
            edge_attr=graph_data['edge_attr'],
            y=graph_data['y'],
            meta=graph_data['meta'],
            num_nodes=graph_data['x_radiomics'].size(0)
        )
        
        return data, self.labels[real_idx]

# ==================== EDGE ENCODER ====================
class EdgeEncoder(nn.Module):
    def __init__(self, edge_feat_dim=128):
        super().__init__()
        self.edge_encoder = nn.Sequential(
            nn.Linear(1, edge_feat_dim),
            nn.LayerNorm(edge_feat_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(edge_feat_dim, edge_feat_dim),
            nn.LayerNorm(edge_feat_dim),
            nn.ReLU()
        )
        
    def forward(self, edge_attr):
        if edge_attr is None:
            return None
        if edge_attr.dim() == 1:
            edge_attr = edge_attr.unsqueeze(1)
        return self.edge_encoder(edge_attr)

# ==================== GRAPH ENCODER ====================
class GraphEncoder(nn.Module):
    def __init__(self, radiomics_dim=107, anatcl_dim=512, hidden_dim=384,
                 num_layers=4, num_heads=6, dropout=0.3, edge_feat_dim=128):
        super().__init__()
        
        self.edge_encoder = EdgeEncoder(edge_feat_dim=edge_feat_dim)
        
        self.feature_proj = nn.Sequential(
            nn.Linear(radiomics_dim + anatcl_dim, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU()
        )
        
        self.gat_layers = nn.ModuleList()
        self.layer_norms = nn.ModuleList()
        
        for i in range(num_layers):
            gat = GATv2Conv(
                in_channels=hidden_dim,
                out_channels=hidden_dim // num_heads,
                heads=num_heads,
                dropout=dropout,
                edge_dim=edge_feat_dim,
                concat=True
            )
            self.gat_layers.append(gat)
            self.layer_norms.append(nn.LayerNorm(hidden_dim))
        
        self.dropout = nn.Dropout(dropout)
        
        self.final_proj = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
    
    def forward(self, x_radiomics, x_anatcl, edge_index, edge_attr, batch, return_intermediate=False):
        x = torch.cat([x_radiomics, x_anatcl], dim=1)
        x = self.feature_proj(x)
        
        edge_features = self.edge_encoder(edge_attr)
        
        intermediate_embeddings = []
        
        for i, (gat, norm) in enumerate(zip(self.gat_layers, self.layer_norms)):
            x_new = gat(x, edge_index, edge_attr=edge_features)
            x_new = norm(x_new)
            x_new = F.elu(x_new)
            x_new = self.dropout(x_new)
            x = x + x_new  # Residual
            
            # Store intermediate representation after each layer
            if return_intermediate:
                h_mean = global_mean_pool(x, batch)
                h_max = global_max_pool(x, batch)
                h_add = global_add_pool(x, batch)
                intermediate_emb = torch.cat([h_mean, h_max, h_add], dim=1)
                intermediate_embeddings.append(intermediate_emb)
        
        # Final embedding (deepest)
        h_mean = global_mean_pool(x, batch)
        h_max = global_max_pool(x, batch)
        h_add = global_add_pool(x, batch)
        
        graph_embedding = torch.cat([h_mean, h_max, h_add], dim=1)
        graph_embedding = self.final_proj(graph_embedding)
        
        if return_intermediate:
            return graph_embedding, intermediate_embeddings
        else:
            return graph_embedding

# ==================== BALANCED HIERARCHICAL LOSS ====================
class BalancedHierarchicalLoss(nn.Module):
    """Improved balanced loss with class-aware weighting and regularization."""
    
    def __init__(self, class_counts):
        super().__init__()
        
        # Calculate inverse frequency weights to handle class imbalance
        total_samples = sum(class_counts)
        inv_freq_weights = [total_samples / (count + 1e-6) for count in class_counts]
        inv_freq_weights = torch.FloatTensor(inv_freq_weights)
        inv_freq_weights = inv_freq_weights / inv_freq_weights.sum() * len(inv_freq_weights)
        
        # Stage-specific weights based on class distribution
        self.stage1_weights = torch.FloatTensor([1.0, 1.0])  # Equal weights
        self.stage2_weights = torch.FloatTensor([1.0, 1.0])  # Equal weights
        self.stage3a_weights = torch.FloatTensor([1.0, 1.0])  # Equal weights
        self.stage3b_weights = torch.FloatTensor([1.0, 0.1])  # Heavily penalize VaD overfitting
        
        print(f"\n📊 Loss Weights:")
        print(f"  S1 (Normal/Abnormal): {self.stage1_weights.tolist()}")
        print(f"  S2 (Early/Late): {self.stage2_weights.tolist()}")
        print(f"  S3a (Preclin/MCI): {self.stage3a_weights.tolist()}")
        print(f"  S3b (AD/VaD): {self.stage3b_weights.tolist()}\n")
    
    def forward(self, outputs, labels):
        device = labels.device
        
        s1_labels = (labels > 0).long()
        s2_labels = ((labels == 3) | (labels == 4)).long()
        s3a_labels = (labels == 2).long()
        s3b_labels = (labels == 4).long()
        
        # Stage 1
        loss1 = F.cross_entropy(
            outputs['stage1'],
            s1_labels,
            weight=self.stage1_weights.to(device)
        )
        
        # Stage 2 (only abnormal)
        abnormal_mask = labels > 0
        if abnormal_mask.sum() > 0:
            loss2 = F.cross_entropy(
                outputs['stage2'][abnormal_mask],
                s2_labels[abnormal_mask],
                weight=self.stage2_weights.to(device)
            )
        else:
            loss2 = torch.tensor(0.0, device=device)
        
        # Stage 3a (only early)
        early_mask = (labels == 1) | (labels == 2)
        if early_mask.sum() > 0:
            loss3a = F.cross_entropy(
                outputs['stage3a'][early_mask],
                s3a_labels[early_mask],
                weight=self.stage3a_weights.to(device)
            )
        else:
            loss3a = torch.tensor(0.0, device=device)
        
        # Stage 3b (only late)
        late_mask = (labels == 3) | (labels == 4)
        if late_mask.sum() > 0:
            loss3b = F.cross_entropy(
                outputs['stage3b'][late_mask],
                s3b_labels[late_mask],
                weight=self.stage3b_weights.to(device)
            )
        else:
            loss3b = torch.tensor(0.0, device=device)
        
        # Enhanced regularization to prevent overfitting and collapse
        l1_reg = 0.001 * sum(torch.mean(torch.abs(p)) for p in [outputs['stage1'], outputs['stage2'], outputs['stage3a'], outputs['stage3b']])
        l2_reg = 0.0001 * sum(torch.mean(p**2) for p in [outputs['stage1'], outputs['stage2'], outputs['stage3a'], outputs['stage3b']])
        
        # Hierarchical loss only
        total_loss = (loss1 + loss2 + loss3a + loss3b + l1_reg + l2_reg)
        
        return total_loss, {
            's1': loss1.item(),
            's2': loss2.item() if isinstance(loss2, torch.Tensor) else 0.0,
            's3a': loss3a.item() if isinstance(loss3a, torch.Tensor) else 0.0,
            's3b': loss3b.item() if isinstance(loss3b, torch.Tensor) else 0.0
        }

# ==================== HIERARCHICAL MODEL ====================
class HierarchicalGATModel(nn.Module):
    def __init__(self, radiomics_dim=107, anatcl_dim=512, hidden_dim=384,
                 num_layers=6, num_heads=6, dropout=0.3, edge_feat_dim=128):
        super().__init__()
        
        # Single multilayer GNN encoder
        self.encoder = GraphEncoder(
            radiomics_dim=radiomics_dim,
            anatcl_dim=anatcl_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            num_heads=num_heads,
            dropout=dropout,
            edge_feat_dim=edge_feat_dim
        )
        
        embedding_dim = hidden_dim * 3  # Raw embedding dimension before final projection
        
        # Progressive depth interception: easier tasks use shallower representations
        # Stage 1 (CTL vs Others): Layer 1 (shallowest)
        # Stage 2 (Early vs Late): Layer 3 (medium)  
        # Stage 3a (Preclinical vs Early MCI): Layer 4 (deeper)
        # Stage 3b (Late MCI vs VaD): Layer 5 (deepest)
        # Direct: Final layer (deepest)
        
        self.stage1_classifier = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim),
            nn.LayerNorm(embedding_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(embedding_dim, 2)
        )
        
        self.stage2_classifier = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim),
            nn.LayerNorm(embedding_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(embedding_dim, 2)
        )
        
        self.stage3a_classifier = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim),
            nn.LayerNorm(embedding_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(embedding_dim, 2)
        )
        
        self.stage3b_classifier = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim),
            nn.LayerNorm(embedding_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(embedding_dim, 2)
        )
        
    
    def forward(self, x_radiomics, x_anatcl, edge_index, edge_attr, batch,
                return_all_stages=False):
        
        # Get final embedding and intermediate representations
        final_emb, intermediate_embs = self.encoder(
            x_radiomics, x_anatcl, edge_index, edge_attr, batch, 
            return_intermediate=True
        )
        
        # Progressive depth interception: evenly spaced readouts at different scales
        # Stage 1 (CTL vs Others): Layer 1 (shallowest) - local features
        stage1_emb = intermediate_embs[0]  # After 1st GAT layer
        
        # Stage 2 (Early vs Late): Layer 2 (medium scale) - intermediate features  
        stage2_emb = intermediate_embs[1]  # After 2nd GAT layer
        
        # Stage 3a (Preclinical vs Early MCI): Layer 3 (deeper scale) - complex features
        stage3a_emb = intermediate_embs[2]  # After 3rd GAT layer
        
        # Stage 3b (Late MCI vs VaD): Layer 4 (deepest scale) - global features
        stage3b_emb = intermediate_embs[3]  # After 4th GAT layer (final)
        
        # Apply stage-specific classifiers to their respective depth embeddings
        stage1_logits = self.stage1_classifier(stage1_emb)
        stage2_logits = self.stage2_classifier(stage2_emb)
        stage3a_logits = self.stage3a_classifier(stage3a_emb)
        stage3b_logits = self.stage3b_classifier(stage3b_emb)
        
        if return_all_stages:
            return {
                'stage1': stage1_logits,
                'stage2': stage2_logits,
                'stage3a': stage3a_logits,
                'stage3b': stage3b_logits,
                'embeddings': {
                    'stage1': stage1_emb,
                    'stage2': stage2_emb,
                    'stage3a': stage3a_emb,
                    'stage3b': stage3b_emb
                },
                'intermediate_embeddings': intermediate_embs
            }
        else:
            # Hierarchical prediction only
            
            # Hierarchical prediction
            s1_pred = torch.argmax(stage1_logits, dim=1)
            s2_pred = torch.argmax(stage2_logits, dim=1)
            s3a_pred = torch.argmax(stage3a_logits, dim=1)
            s3b_pred = torch.argmax(stage3b_logits, dim=1)
            
            hierarchical_pred = torch.zeros_like(s1_pred)
            
            for i in range(s1_pred.size(0)):
                if s1_pred[i] == 0:
                    hierarchical_pred[i] = 0  # CTL
                else:
                    if s2_pred[i] == 0:
                        # Early
                        if s3a_pred[i] == 0:
                            hierarchical_pred[i] = 1  # Preclinical
                        else:
                            hierarchical_pred[i] = 2  # MCI
                    else:
                        # Late
                        if s3b_pred[i] == 0:
                            hierarchical_pred[i] = 3  # AD
                        else:
                            hierarchical_pred[i] = 4  # VaD
            return {
                'final_pred': hierarchical_pred,
                'stage_logits': {
                    'stage1': stage1_logits,
                    'stage2': stage2_logits,
                    'stage3a': stage3a_logits,
                    'stage3b': stage3b_logits
                }
            }

# ==================== DDP SETUP ====================
def setup_ddp(rank, world_size):
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '12355'
    os.environ['NCCL_DEBUG'] = 'WARN'
    
    try:
        # Set device before initializing process group
        torch.cuda.set_device(rank)
        dist.init_process_group(backend='nccl', rank=rank, world_size=world_size, device_id=rank)
        dist.barrier()
        if rank == 0:
            print(f"✓ DDP initialized with {world_size} GPUs")
        return True
    except Exception as e:
        print(f"[Rank {rank}] DDP failed: {e}")
        return False

def cleanup_ddp():
    if dist.is_initialized():
        dist.destroy_process_group()

def load_graphs(graph_dir):
    with open(os.path.join(graph_dir, 'train_graphs.pkl'), 'rb') as f:
        train_graphs = pickle.load(f)
    with open(os.path.join(graph_dir, 'val_graphs.pkl'), 'rb') as f:
        val_graphs = pickle.load(f)
    with open(os.path.join(graph_dir, 'test_graphs.pkl'), 'rb') as f:
        test_graphs = pickle.load(f)
    
    with open(os.path.join(graph_dir, 'train_labels.pkl'), 'rb') as f:
        train_labels = pickle.load(f)
    with open(os.path.join(graph_dir, 'val_labels.pkl'), 'rb') as f:
        val_labels = pickle.load(f)
    with open(os.path.join(graph_dir, 'test_labels.pkl'), 'rb') as f:
        test_labels = pickle.load(f)
    
    with open(os.path.join(graph_dir, 'train_metadata.pkl'), 'rb') as f:
        train_metadata = pickle.load(f)
    with open(os.path.join(graph_dir, 'val_metadata.pkl'), 'rb') as f:
        val_metadata = pickle.load(f)
    with open(os.path.join(graph_dir, 'test_metadata.pkl'), 'rb') as f:
        test_metadata = pickle.load(f)
    
    with open(os.path.join(graph_dir, 'config.yaml'), 'r') as f:
        config = yaml.safe_load(f)
    
    return {
        'train': (train_graphs, train_labels, train_metadata),
        'val': (val_graphs, val_labels, val_metadata),
        'test': (test_graphs, test_labels, test_metadata),
        'config': config
    }

def collate_fn(batch):
    return batch

# ==================== TRAINING ====================
def train_epoch(model, loader, criterion, optimizer, scheduler, device, rank, 
                epoch, gpu_monitor=None, log_wandb=False, metrics_logger=None,
                stat_efficiency_tracker=None, global_step=0, batch_size=32, gpu_id_mapping=None):
    model.train()
    total_loss = 0
    all_preds = []
    all_labels = []
    
    # Timing and throughput tracking
    epoch_start_time = time.time()
    batch_times = []
    samples_processed = 0
    samples_successful = 0
    batches_failed = 0
    
    # Initialize statistical efficiency tracker for this epoch if not provided
    if stat_efficiency_tracker is None:
        stat_efficiency_tracker = StatisticalEfficiencyTracker(window_size=10, batch_size=batch_size)
    
    if rank == 0:
        pbar = tqdm(loader, desc="Training")
    else:
        pbar = loader
    
    for batch_idx, batch_data in enumerate(pbar):
        batch_start_time = time.time()
        
        try:
            batch_list = [data for data, label in batch_data]
            batch = Batch.from_data_list(batch_list).to(device)
            
            if batch.x_radiomics.size(0) == 0:
                continue
            
            batch_size = len(batch_list)
            samples_processed += batch_size
            
            optimizer.zero_grad()
            
            edge_attr = batch.edge_attr if hasattr(batch, 'edge_attr') else None
            
            outputs = model(
                batch.x_radiomics,
                batch.x_anatcl,
                batch.edge_index,
                edge_attr,
                batch.batch,
                return_all_stages=True
            )
            
            loss, loss_components = criterion(outputs, batch.y)
            
            if torch.isnan(loss) or torch.isinf(loss):
                batches_failed += 1
                continue
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)
            optimizer.step()
            if scheduler:
                scheduler.step()
            
            total_loss += loss.item()
            samples_successful += batch_size
            
            with torch.no_grad():
                pred_outputs = model(
                    batch.x_radiomics,
                    batch.x_anatcl,
                    batch.edge_index,
                    edge_attr,
                    batch.batch,
                    return_all_stages=False
                )
                preds = pred_outputs['final_pred']
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(batch.y.cpu().numpy())
            
            batch_time = time.time() - batch_start_time
            batch_times.append(batch_time)
            
            if rank == 0 and batch_idx % 10 == 0:
                # Throughput = (total samples processed) / (elapsed time since epoch start)
                # This gives cumulative throughput: samples/sec
                elapsed_time = time.time() - epoch_start_time
                current_throughput = samples_processed / elapsed_time if elapsed_time > 0 else 0
                
                # Statistical Efficiency = |Δloss| / batch_size (window_size = 1 for epoch differences)
                current_stat_efficiency = stat_efficiency_tracker.update(loss.item())
                smoothed_stat_efficiency = stat_efficiency_tracker.get_smoothed_efficiency()
                
                # Goodput = Throughput × Statistical Efficiency
                current_goodput = current_throughput * smoothed_stat_efficiency
                
                current_lr = optimizer.param_groups[0]['lr']
                batch_success_rate = (batch_idx + 1 - batches_failed) / max(batch_idx + 1, 1)
                
                gpu_stats = gpu_monitor.get_stats(gpu_id_mapping) if gpu_monitor else {}
                
                if metrics_logger:
                    batch_metrics = {
                        'loss': loss.item(),
                        'batch_time': batch_time,
                        'throughput': current_throughput,
                        'goodput': current_goodput,
                        'statistical_efficiency': smoothed_stat_efficiency,
                        'batch_success_rate': batch_success_rate,
                        'learning_rate': current_lr,
                    }
                    metrics_logger.log_batch(epoch, batch_idx, global_step, batch_metrics, gpu_stats)
                
                if log_wandb and WANDB_AVAILABLE:
                    wandb_log = {
                        'train/batch_loss': loss.item(),
                        'train/batch_time_seconds': batch_time,
                        'train/learning_rate': current_lr,
                        'performance/throughput_samples_per_sec': current_throughput,
                        'performance/statistical_efficiency_ratio': smoothed_stat_efficiency,
                        'performance/goodput_progress_per_sec': current_goodput,
                        'performance/batches_failed': batches_failed,
                        'performance/batch_success_rate': batch_success_rate,
                    }
                    
                    # Loss components
                    for key, value in loss_components.items():
                        wandb_log[f'train/loss_{key}'] = value
                    
                    # GPU stats
                    wandb_log.update(gpu_stats)
                    
                    wandb.log(wandb_log, step=global_step)
                
                # Increment global step
                global_step += 1
            
            if rank == 0:
                pbar.set_postfix({'loss': f'{loss.item():.4f}'})
                
        except RuntimeError as e:
            if "out of memory" in str(e):
                torch.cuda.empty_cache()
                continue
            raise e
    
    epoch_time = time.time() - epoch_start_time
    
    accuracy = accuracy_score(all_labels, all_preds)
    balanced_acc = balanced_accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average='macro')
    
    avg_batch_time = np.mean(batch_times) if batch_times else 0
    throughput = samples_processed / epoch_time if epoch_time > 0 else 0
    statistical_efficiency = stat_efficiency_tracker.get_smoothed_efficiency()
    goodput = throughput * statistical_efficiency
    
    return {
        'loss': total_loss / max(len(loader), 1),
        'accuracy': accuracy,
        'balanced_accuracy': balanced_acc,
        'f1_score': f1,
        'epoch_time': epoch_time,
        'avg_batch_time': avg_batch_time,
        'throughput': throughput,
        'statistical_efficiency': statistical_efficiency,
        'goodput': goodput,
        'samples_processed': samples_processed,
        'samples_successful': samples_successful,
        'batches_failed': batches_failed,
    }, global_step

def evaluate(model, loader, criterion, device, phase="Val", rank=0, 
             epoch=0, gpu_monitor=None, log_wandb=False, global_step=0, gpu_id_mapping=None):
    model.eval()
    total_loss = 0
    all_preds = []
    all_labels = []
    
    # Stage-specific tracking
    s1_preds, s1_labels = [], []
    s2_preds, s2_labels = [], []
    s3a_preds, s3a_labels = [], []
    s3b_preds, s3b_labels = [], []
    
    # Timing
    eval_start_time = time.time()
    samples_processed = 0
    
    with torch.no_grad():
        if rank == 0:
            pbar = tqdm(loader, desc=phase)
        else:
            pbar = loader
            
        for batch_data in pbar:
            try:
                batch_list = [data for data, label in batch_data]
                batch = Batch.from_data_list(batch_list).to(device)
                
                if batch.x_radiomics.size(0) == 0:
                    continue
                
                batch_size = len(batch_list)
                samples_processed += batch_size
                
                edge_attr = batch.edge_attr if hasattr(batch, 'edge_attr') else None
                
                outputs = model(
                    batch.x_radiomics,
                    batch.x_anatcl,
                    batch.edge_index,
                    edge_attr,
                    batch.batch,
                    return_all_stages=True
                )
                
                loss, loss_components = criterion(outputs, batch.y)
                total_loss += loss.item()
                
                pred_outputs = model(
                    batch.x_radiomics,
                    batch.x_anatcl,
                    batch.edge_index,
                    edge_attr,
                    batch.batch,
                    return_all_stages=False
                )
                
                all_preds.extend(pred_outputs['final_pred'].cpu().numpy())
                all_labels.extend(batch.y.cpu().numpy())
                
                # Track stage predictions
                s1_pred = torch.argmax(outputs['stage1'], dim=1)
                s1_label = (batch.y > 0).long()
                s1_preds.extend(s1_pred.cpu().numpy())
                s1_labels.extend(s1_label.cpu().numpy())
                
                abnormal_mask = batch.y > 0
                if abnormal_mask.sum() > 0:
                    s2_pred = torch.argmax(outputs['stage2'][abnormal_mask], dim=1)
                    s2_label = ((batch.y[abnormal_mask] == 3) | (batch.y[abnormal_mask] == 4)).long()
                    s2_preds.extend(s2_pred.cpu().numpy())
                    s2_labels.extend(s2_label.cpu().numpy())
                
                early_mask = (batch.y == 1) | (batch.y == 2)
                if early_mask.sum() > 0:
                    s3a_pred = torch.argmax(outputs['stage3a'][early_mask], dim=1)
                    s3a_label = (batch.y[early_mask] == 2).long()
                    s3a_preds.extend(s3a_pred.cpu().numpy())
                    s3a_labels.extend(s3a_label.cpu().numpy())
                
                late_mask = (batch.y == 3) | (batch.y == 4)
                if late_mask.sum() > 0:
                    s3b_pred = torch.argmax(outputs['stage3b'][late_mask], dim=1)
                    s3b_label = (batch.y[late_mask] == 4).long()
                    s3b_preds.extend(s3b_pred.cpu().numpy())
                    s3b_labels.extend(s3b_label.cpu().numpy())
                    
            except RuntimeError as e:
                if "out of memory" in str(e):
                    torch.cuda.empty_cache()
                    continue
                raise e
    
    eval_time = time.time() - eval_start_time
    throughput = samples_processed / eval_time if eval_time > 0 else 0
    
    accuracy = accuracy_score(all_labels, all_preds)
    balanced_acc = balanced_accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average='macro')
    
    s1_acc = accuracy_score(s1_labels, s1_preds) if s1_labels else 0.0
    s2_acc = accuracy_score(s2_labels, s2_preds) if s2_labels else 0.0
    s3a_acc = accuracy_score(s3a_labels, s3a_preds) if s3a_labels else 0.0
    s3b_acc = accuracy_score(s3b_labels, s3b_preds) if s3b_labels else 0.0
    
    per_class_acc = []
    per_class_f1 = []
    for class_id in range(5):
        mask = np.array(all_labels) == class_id
        if mask.sum() > 0:
            acc = accuracy_score(np.array(all_labels)[mask], np.array(all_preds)[mask])
            # Per-class F1
            binary_labels = (np.array(all_labels) == class_id).astype(int)
            binary_preds = (np.array(all_preds) == class_id).astype(int)
            class_f1 = f1_score(binary_labels, binary_preds, zero_division=0)
        else:
            acc = 0.0
            class_f1 = 0.0
        per_class_acc.append(acc)
        per_class_f1.append(class_f1)
    
    if rank == 0 and log_wandb and WANDB_AVAILABLE:
        prefix = phase.lower()
        wandb_log = {
            f'{prefix}/loss': total_loss / max(len(loader), 1),
            f'{prefix}/accuracy': accuracy,
            f'{prefix}/balanced_accuracy': balanced_acc,
            f'{prefix}/f1_score': f1,
            f'{prefix}/eval_time_seconds': eval_time,
            f'{prefix}/s1_acc': s1_acc,
            f'{prefix}/s2_acc': s2_acc,
            f'{prefix}/s3a_acc': s3a_acc,
            f'{prefix}/s3b_acc': s3b_acc,
            f'performance/{prefix}_throughput_samples_per_sec': throughput,
        }
        
        # Per-class metrics
        for i, name in enumerate(CLASS_NAMES):
            wandb_log[f'{prefix}/acc_{name}'] = per_class_acc[i]
            wandb_log[f'{prefix}/f1_{name}'] = per_class_f1[i]
        
        # GPU stats
        if gpu_monitor:
            gpu_stats = gpu_monitor.get_stats(gpu_id_mapping)
            wandb_log.update(gpu_stats)
        
        # Confusion matrix
        cm = confusion_matrix(all_labels, all_preds)
        wandb_log[f'{prefix}/confusion_matrix'] = wandb.plot.confusion_matrix(
            probs=None,
            y_true=all_labels,
            preds=all_preds,
            class_names=CLASS_NAMES
        )
        
        wandb.log(wandb_log, step=global_step)
    
    return {
        'loss': total_loss / max(len(loader), 1),
        'accuracy': accuracy,
        'balanced_accuracy': balanced_acc,
        'f1_score': f1,
        'per_class_accuracy': per_class_acc,
        'per_class_f1': per_class_f1,
        's1_acc': s1_acc,
        's2_acc': s2_acc,
        's3a_acc': s3a_acc,
        's3b_acc': s3b_acc,
        'all_preds': all_preds,
        'all_labels': all_labels,
        'eval_time': eval_time,
        'throughput': throughput
    }

# ==================== MAIN WORKER ====================
def train_worker(rank, world_size, args):
    try:
        if not setup_ddp(rank, world_size):
            return
        
        device = torch.device(f'cuda:{rank}')
        is_main = (rank == 0)
        
        # Initialize wandb only on main process
        if is_main and not args.disable_wandb and WANDB_AVAILABLE:
            # Generate run name if not provided
            if args.wandb_run_name is None:
                timestamp = time.strftime("%Y%m%d_%H%M%S")
                args.wandb_run_name = f"hierarchical-gat-{world_size}gpu-{timestamp}"
            
            # Initialize wandb
            wandb.init(
                project=args.wandb_project,
                name=args.wandb_run_name,
                tags=args.wandb_tags + ["hierarchical-gat", f"{world_size}gpu"],
                config={
                    "graph_dir": args.graph_dir,
                    "output_dir": args.output_dir,
                    "hidden_dim": args.hidden_dim,
                    "num_layers": args.num_layers,
                    "num_heads": args.num_heads,
                    "dropout": args.dropout,
                    "edge_feat_dim": args.edge_feat_dim,
                    "batch_size": args.batch_size,
                    "lr": args.lr,
                    "weight_decay": args.weight_decay,
                    "pct_start": args.pct_start,
                    "epochs": args.epochs,
                    "patience": args.patience,
                    "world_size": world_size,
                    "normalize_efficiency": args.normalize_efficiency,
                    "seed": args.seed,
                }
            )
            print(f"✅ Wandb initialized: {args.wandb_project}/{args.wandb_run_name}")
        elif not WANDB_AVAILABLE:
            print("⚠️  Wandb not available - install with: pip install wandb")
        elif args.disable_wandb:
            print("⚠️  Wandb logging disabled")
        
        # Initialize local metrics logger (before model loading)
        if is_main:
            metrics_logger = MetricsLogger(args.output_dir, rank=rank)
            
            # Show GPU diagnostics
            print("\n" + "="*80)
            print("GPU CONFIGURATION DIAGNOSTICS")
            print("="*80)
            print(f"CUDA_VISIBLE_DEVICES: {os.environ.get('CUDA_VISIBLE_DEVICES', 'Not set (all GPUs visible)')}")
            print(f"World Size (# GPUs to use): {world_size}")
            print(f"Torch visible GPU count: {torch.cuda.device_count()}")
            
            # Show physical GPU mapping
            if NVML_AVAILABLE:
                print("\nPhysical GPU Mapping:")
                for i in range(min(world_size, torch.cuda.device_count())):
                    try:
                        handle = pynvml.nvmlDeviceGetHandleByIndex(i)
                        pci_info = pynvml.nvmlDeviceGetPciInfo(handle)
                        uuid = pynvml.nvmlDeviceGetUUID(handle)
                        print(f"  Logical GPU {i} -> {torch.cuda.get_device_name(i)}")
                        print(f"    PCI Bus ID: {pci_info.busId.decode()}")
                        print(f"    UUID: {uuid.decode()}")
                    except:
                        print(f"  Logical GPU {i} -> {torch.cuda.get_device_name(i)}")
            
            print(f"\nDDP will use logical GPU indices: 0 to {world_size-1}")
            print("="*80 + "\n")
        
        data = load_graphs(args.graph_dir)
        config = data['config']
        
        if is_main:
            print("\n" + "="*80)
            print("SIMPLE BALANCED HIERARCHICAL GAT")
            print("="*80)
            print("Strategy: Oversample ALL classes to majority + Equal stage weighting")
            print("="*80 + "\n")
            os.makedirs(args.output_dir, exist_ok=True)
        
        train_labels = data['train'][1]
        class_counts = [train_labels.count(i) for i in range(5)]
        
        if is_main:
            print("📊 Original class distribution:")
            for i, name in enumerate(CLASS_NAMES):
                print(f"  {name}: {class_counts[i]}")
        
        # Create datasets
        train_dataset = BalancedDataset(*data['train'], mode='train')
        val_dataset = BalancedDataset(*data['val'], mode='val')
        test_dataset = BalancedDataset(*data['test'], mode='test')
        
        if is_main:
            print(f"\n📦 After oversampling: {len(train_dataset)} training samples")
            rebalanced = [train_dataset.labels[train_dataset.indices[i]] for i in range(len(train_dataset))]
            rebal_counts = Counter(rebalanced)
            print("Rebalanced distribution:")
            for i, name in enumerate(CLASS_NAMES):
                print(f"  {name}: {rebal_counts[i]}")
        
        # Create loaders
        train_sampler = DistributedSampler(train_dataset, num_replicas=world_size, rank=rank, shuffle=True)
        val_sampler = DistributedSampler(val_dataset, num_replicas=world_size, rank=rank, shuffle=False)
        test_sampler = DistributedSampler(test_dataset, num_replicas=world_size, rank=rank, shuffle=False)
        
        train_loader = DataLoader(train_dataset, batch_size=args.batch_size, sampler=train_sampler,
                                 collate_fn=collate_fn, num_workers=0, pin_memory=True)
        val_loader = DataLoader(val_dataset, batch_size=args.batch_size, sampler=val_sampler,
                               collate_fn=collate_fn, num_workers=0, pin_memory=True)
        test_loader = DataLoader(test_dataset, batch_size=args.batch_size, sampler=test_sampler,
                                collate_fn=collate_fn, num_workers=0, pin_memory=True)
        
        # Create model
        model = HierarchicalGATModel(
            radiomics_dim=config['radiomics_dim'],
            anatcl_dim=config['anatcl_dim'],
            hidden_dim=args.hidden_dim,
            num_layers=args.num_layers,
            num_heads=args.num_heads,
            dropout=args.dropout,
            edge_feat_dim=args.edge_feat_dim
        ).to(device)
        
        model = DDP(model, device_ids=[rank], output_device=rank, find_unused_parameters=True)
        
        if is_main:
            print(f"\n🏗️  Model: {sum(p.numel() for p in model.parameters()):,} parameters\n")
            
            # Initialize GPU monitor after model is loaded (GPUs now have memory allocated)
            
            # Get the actual physical GPU IDs from CUDA_VISIBLE_DEVICES
            cuda_visible_devices = os.environ.get('CUDA_VISIBLE_DEVICES', None)
            if cuda_visible_devices:
                try:
                    physical_gpu_ids = [int(x.strip()) for x in cuda_visible_devices.split(',')]
                    
                    # Use the physical GPU IDs for monitoring
                    gpu_monitor = GPUMonitor(physical_gpu_ids)
                    
                    # Create mapping for wandb logging (physical -> logical)
                    gpu_id_mapping = {physical_id: logical_id for logical_id, physical_id in enumerate(physical_gpu_ids)}
                    
                except ValueError as e:
                    logical_gpu_ids = list(range(world_size))
                    gpu_monitor = GPUMonitor(logical_gpu_ids)
                    gpu_id_mapping = {logical_id: logical_id for logical_id in logical_gpu_ids}
            else:
                logical_gpu_ids = list(range(world_size))
                gpu_monitor = GPUMonitor(logical_gpu_ids)
                gpu_id_mapping = {logical_id: logical_id for logical_id in logical_gpu_ids}
        else:
            gpu_monitor = None
            metrics_logger = None
            gpu_id_mapping = None
        
        criterion = BalancedHierarchicalLoss(class_counts=class_counts)
            
        optimizer = torch.optim.AdamW(
            model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
        betas=(0.9, 0.999),  # More conservative momentum
        eps=1e-8
        )
            
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
        max_lr=args.lr,
        epochs=args.epochs,
            steps_per_epoch=len(train_loader),
        pct_start=args.pct_start,
        div_factor=10,  # Start with lr/10
            final_div_factor=100  # End with lr/1000
            )
            
        best_f1_score = 0
        patience = 0
        
        # Initialize statistical efficiency tracker
        stat_efficiency_tracker = StatisticalEfficiencyTracker(window_size=10, batch_size=args.batch_size, normalize=args.normalize_efficiency)
        
        # Global step counter for wandb
        global_step = 0
        
        # Training loop
        for epoch in range(args.epochs):
            train_sampler.set_epoch(epoch)
            dist.barrier()
            
            train_metrics, global_step = train_epoch(
                model, train_loader, criterion, optimizer, scheduler, 
                device, rank, epoch, gpu_monitor, not args.disable_wandb, metrics_logger,
                stat_efficiency_tracker, global_step, args.batch_size, gpu_id_mapping
            )
            val_metrics = evaluate(
                model, val_loader, criterion, device, "Val", rank, 
                epoch, gpu_monitor, not args.disable_wandb, global_step, gpu_id_mapping
            )
                
            if is_main:
                print(f"\n{'='*80}")
                print(f"Epoch {epoch+1}/{args.epochs}")
                print(f"{'='*80}")
                print(f"Train: Loss={train_metrics['loss']:.4f} | Acc={train_metrics['accuracy']:.4f} | BalAcc={train_metrics['balanced_accuracy']:.4f} | F1={train_metrics['f1_score']:.4f}")
                print(f"       Time={train_metrics['epoch_time']:.2f}s | Throughput={train_metrics['throughput']:.2f} samp/s")
                print(f"       Stat Efficiency={train_metrics['statistical_efficiency']:.4f} | Goodput={train_metrics['goodput']:.2f} progress/s")
                print(f"       (Goodput = Throughput × Stat_Eff = {train_metrics['throughput']:.2f} × {train_metrics['statistical_efficiency']:.4f} = {train_metrics['goodput']:.2f})")
                print(f"       Successful: {train_metrics['samples_successful']}/{train_metrics['samples_processed']} | Failed batches: {train_metrics['batches_failed']}")
                print(f"Val:   Loss={val_metrics['loss']:.4f} | Acc={val_metrics['accuracy']:.4f} | BalAcc={val_metrics['balanced_accuracy']:.4f} | F1={val_metrics['f1_score']:.4f}")
                print(f"       Time={val_metrics['eval_time']:.2f}s | Throughput={val_metrics['throughput']:.2f} samp/s")
                
                print(f"\nStage Performance:")
                print(f"  Stage 1 (Normal/Abnormal): {val_metrics['s1_acc']:.4f}")
                print(f"  Stage 2 (Early/Late): {val_metrics['s2_acc']:.4f}")
                print(f"  Stage 3a (Preclin/MCI): {val_metrics['s3a_acc']:.4f}")
                print(f"  Stage 3b (AD/VaD): {val_metrics['s3b_acc']:.4f}")
                    
                print(f"\nPer-Class Accuracy:")
                for i, (name, acc) in enumerate(zip(CLASS_NAMES, val_metrics['per_class_accuracy'])):
                    print(f"  {name:<12}: {acc:.4f}")
                
                gpu_stats = gpu_monitor.get_stats(gpu_id_mapping) if gpu_monitor else {}
                
                if metrics_logger:
                    metrics_logger.log_epoch(epoch + 1, train_metrics, val_metrics, gpu_stats)
                
                if not args.disable_wandb and WANDB_AVAILABLE:
                    epoch_log = {
                        'epoch': epoch + 1,
                        
                        # Training metrics
                        'train/epoch_loss': train_metrics['loss'],
                        'train/epoch_accuracy': train_metrics['accuracy'],
                        'train/epoch_balanced_accuracy': train_metrics['balanced_accuracy'],
                        'train/epoch_f1': train_metrics['f1_score'],
                        'train/epoch_time_seconds': train_metrics['epoch_time'],
                        'performance/train_throughput_samples_per_sec': train_metrics['throughput'],
                        'performance/train_statistical_efficiency_ratio': train_metrics['statistical_efficiency'],
                        'performance/train_goodput_progress_per_sec': train_metrics['goodput'],
                        'performance/train_batch_success_rate': train_metrics['samples_successful'] / max(train_metrics['samples_processed'], 1),
                        
                        # Validation metrics
                        'val/epoch_loss': val_metrics['loss'],
                        'val/epoch_accuracy': val_metrics['accuracy'],
                        'val/epoch_balanced_accuracy': val_metrics['balanced_accuracy'],
                        'val/epoch_f1': val_metrics['f1_score'],
                        'val/epoch_time_seconds': val_metrics['eval_time'],
                        'performance/val_throughput_samples_per_sec': val_metrics['throughput'],
                        'val/stage1_accuracy': val_metrics['s1_acc'],
                        'val/stage2_accuracy': val_metrics['s2_acc'],
                        'val/stage3a_accuracy': val_metrics['s3a_acc'],
                        'val/stage3b_accuracy': val_metrics['s3b_acc'],
                        'val/ctl_accuracy': val_metrics['per_class_accuracy'][0],
                        'val/preclinical_accuracy': val_metrics['per_class_accuracy'][1],
                        'val/mci_accuracy': val_metrics['per_class_accuracy'][2],
                        'val/ad_accuracy': val_metrics['per_class_accuracy'][3],
                        'val/vad_accuracy': val_metrics['per_class_accuracy'][4],
                        'learning_rate': optimizer.param_groups[0]['lr'],
                        'patience': patience,
                    }
                    
                    # GPU stats at epoch level
                    epoch_log.update(gpu_stats)
                    
                    wandb.log(epoch_log, step=global_step)
                
            if is_main and val_metrics['f1_score'] > best_f1_score:
                best_f1_score = val_metrics['f1_score']
                patience = 0
                print(f"\n🎯 New best! F1 Score: {best_f1_score:.4f}")
                
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.module.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict(),
                    'best_f1_score': float(best_f1_score),
                    'val_metrics': val_metrics
                }, os.path.join(args.output_dir, 'best_model.pth'))
            elif is_main:
                patience += 1
                print(f"  Patience: {patience}/{args.patience}")
                
                # Learning rate monitoring
                current_lr = optimizer.param_groups[0]['lr']
                print(f"  Current LR: {current_lr:.6f}")
                
            if is_main and patience >= args.patience:
                print(f"\n⏹️  Early stopping")
                break
            
            dist.barrier()
        
        # Final test
        if is_main:
            print(f"\n{'='*80}")
            print("📊 FINAL TEST EVALUATION")
            print(f"{'='*80}")
            
            checkpoint = torch.load(os.path.join(args.output_dir, 'best_model.pth'), 
                                   map_location=device, weights_only=False)
            model.module.load_state_dict(checkpoint['model_state_dict'])
        
        dist.barrier()
        
        test_metrics = evaluate(
            model, test_loader, criterion, device, "Test", rank,
            epoch=args.epochs, gpu_monitor=gpu_monitor, log_wandb=not args.disable_wandb,
            global_step=global_step, gpu_id_mapping=gpu_id_mapping
        )
        
        if is_main:
            print(f"\nTest Results:")
            print(f"  Accuracy: {test_metrics['accuracy']:.4f}")
            print(f"  Balanced Accuracy: {test_metrics['balanced_accuracy']:.4f}")
            print(f"  F1 Score: {test_metrics['f1_score']:.4f}")
            print(f"  Evaluation Time: {test_metrics['eval_time']:.2f}s")
            print(f"  Throughput: {test_metrics['throughput']:.2f} samples/s")
            print(f"\nPer-Class:")
            for i, (name, acc, f1) in enumerate(zip(CLASS_NAMES, test_metrics['per_class_accuracy'], test_metrics['per_class_f1'])):
                print(f"  {name}: Acc={acc:.4f}, F1={f1:.4f}")
            
            print(f"\n{classification_report(test_metrics['all_labels'], test_metrics['all_preds'], target_names=CLASS_NAMES, digits=4, zero_division=0)}")
            
            # Save results
            results = {
                'test_accuracy': float(test_metrics['accuracy']),
                'test_balanced_accuracy': float(test_metrics['balanced_accuracy']),
                'test_f1_score': float(test_metrics['f1_score']),
                'per_class_accuracy': [float(x) for x in test_metrics['per_class_accuracy']],
                'per_class_f1': [float(x) for x in test_metrics['per_class_f1']],
                'test_time': float(test_metrics['eval_time']),
                'test_throughput': float(test_metrics['throughput']),
                'class_names': CLASS_NAMES
            }
            
            with open(os.path.join(args.output_dir, 'test_results.json'), 'w') as f:
                json.dump(results, f, indent=2)
            
            if not args.disable_wandb and WANDB_AVAILABLE:
                wandb.run.summary.update({
                    'test_accuracy': test_metrics['accuracy'],
                    'test_balanced_accuracy': test_metrics['balanced_accuracy'],
                    'test_f1_score': test_metrics['f1_score'],
                    'test_time': test_metrics['eval_time'],
                    'test_throughput': test_metrics['throughput']
                })
                
                # Save final confusion matrix
                wandb.log({
                    'test/final_confusion_matrix': wandb.plot.confusion_matrix(
                        probs=None,
                        y_true=test_metrics['all_labels'],
                        preds=test_metrics['all_preds'],
                        class_names=CLASS_NAMES
                    )
                })
                
                wandb.finish()
            
            print(f"\nTraining complete. Results saved to {args.output_dir}")
        
        # Close metrics logger
        if is_main and metrics_logger:
            metrics_logger.close()
        
        dist.barrier()
        
    except Exception as e:
        print(f"[Rank {rank}] Error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        # Ensure metrics logger is closed even on error
        if is_main and 'metrics_logger' in locals() and metrics_logger:
            metrics_logger.close()
        cleanup_ddp()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--graph_dir', required=True)
    parser.add_argument('--output_dir', required=True)
    parser.add_argument('--hidden_dim', type=int, default=384)
    parser.add_argument('--num_layers', type=int, default=4)
    parser.add_argument('--num_heads', type=int, default=6)
    parser.add_argument('--dropout', type=float, default=0.3)
    parser.add_argument('--edge_feat_dim', type=int, default=128)
    parser.add_argument('--batch_size', type=int, default=16)  # Increased from 8
    parser.add_argument('--lr', type=float, default=0.001)   # Increased back up
    parser.add_argument('--weight_decay', type=float, default=1e-4)  # Increased from 1e-5
    parser.add_argument('--pct_start', type=float, default=0.1)  # Reduced warmup
    parser.add_argument('--epochs', type=int, default=200)  # Increased epochs
    parser.add_argument('--patience', type=int, default=50)  # Increased patience
    parser.add_argument('--world_size', type=int, default=None)
    parser.add_argument('--normalize_efficiency', action='store_true', default=True,
                        help='Normalize statistical efficiency to [0, 1] range (default: True)')
    parser.add_argument('--no_normalize_efficiency', dest='normalize_efficiency', action='store_false',
                        help='Use raw statistical efficiency values (|Δloss|/batch_size) without normalization')
    
    # Wandb arguments
    parser.add_argument('--wandb_project', type=str, default='ml815-project',
                        help='Wandb project name')
    parser.add_argument('--wandb_run_name', type=str, default=None,
                        help='Wandb run name (if None, will be auto-generated)')
    parser.add_argument('--wandb_tags', type=str, nargs='*', default=[],
                        help='Wandb tags for the run')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed for reproducibility')
    parser.add_argument('--disable_wandb', action='store_true',
                        help='Disable wandb logging')
    
    args = parser.parse_args()
    
    if args.world_size is None:
        args.world_size = torch.cuda.device_count()
    
    # Set random seed for reproducibility
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
    
    # Wandb initialization is now handled in train_worker
    
    print(f"\n{'='*80}")
    print("SIMPLE BALANCED HIERARCHICAL GAT")
    print(f"{'='*80}")
    print(f"GPUs: {args.world_size}")
    print(f"Epochs: {args.epochs}")
    print(f"Strategy: Oversample ALL classes + Equal stage weighting")
    print(f"Statistical Efficiency Normalization: {'ON' if args.normalize_efficiency else 'OFF'}")
    print(f"Random Seed: {args.seed}")
    print(f"{'='*80}\n")
    
    mp.spawn(train_worker, args=(args.world_size, args), nprocs=args.world_size, join=True)

if __name__ == "__main__":
    main()