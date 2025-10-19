#!/usr/bin/env python3
"""
Simple Balanced Hierarchical GAT - Direct Approach
No curriculum learning - just balanced training from the start
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..', 'NeuroPath', 'src'))

import argparse
import random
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
import warnings

CLASS_NAMES = ["CTL", "Preclinical", "MCI", "AD", "VaD"]

warnings.filterwarnings("ignore", category=UserWarning, module=r"torch_geometric\.warnings")

# ==================== SIMPLE BALANCED DATASET ====================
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

# ==================== SIMPLE BALANCED LOSS ====================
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
            
            
            # # Debug: Print stage predictions occasionally
            # if hasattr(self, '_debug_counter'):
            #     self._debug_counter += 1
            # else:
            #     self._debug_counter = 1
            
            # if self._debug_counter % 50 == 0:  # Print every 50 batches
            #     print(f"\n🔍 Debug - Stage predictions (batch {self._debug_counter}):")
            #     print(f"  Direct: {direct_pred.cpu().numpy()[:10]}")
            #     print(f"  Hierarchical: {hierarchical_pred.cpu().numpy()[:10]}")
            #     print(f"  Final: {final_pred.cpu().numpy()[:10]}")
            #     print(f"  S1 (Normal/Abnormal): {s1_pred.cpu().numpy()[:10]}")
            #     print(f"  S2 (Early/Late): {s2_pred.cpu().numpy()[:10]}")
            #     print(f"  S3a (Preclin/MCI): {s3a_pred.cpu().numpy()[:10]}")
            #     print(f"  S3b (AD/VaD): {s3b_pred.cpu().numpy()[:10]}")
                
            #     # Also print the raw logits to see what's happening
            #     print(f"  Direct logits: {direct_logits[:3].cpu().detach().numpy()}")
            #     print(f"  S1 logits: {stage1_logits[:3].cpu().detach().numpy()}")
            #     print(f"  S2 logits: {stage2_logits[:3].cpu().detach().numpy()}")
            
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
def train_epoch(model, loader, criterion, optimizer, scheduler, device, rank):
    model.train()
    total_loss = 0
    all_preds = []
    all_labels = []
    
    if rank == 0:
        pbar = tqdm(loader, desc="Training")
    else:
        pbar = loader
    
    for batch_data in pbar:
        try:
            batch_list = [data for data, label in batch_data]
            batch = Batch.from_data_list(batch_list).to(device)
            
            if batch.x_radiomics.size(0) == 0:
                continue
            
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
            
            loss, _ = criterion(outputs, batch.y)
            
            if torch.isnan(loss) or torch.isinf(loss):
                continue
            
            loss.backward()
            # Enhanced gradient clipping to prevent exploding gradients
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)  # Reduced from 1.0
            optimizer.step()
            if scheduler:
                scheduler.step()
            
            total_loss += loss.item()
            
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
            
            if rank == 0:
                pbar.set_postfix({'loss': f'{loss.item():.4f}'})
                
        except RuntimeError as e:
            if "out of memory" in str(e):
                torch.cuda.empty_cache()
                continue
            raise e
    
    accuracy = accuracy_score(all_labels, all_preds)
    balanced_acc = balanced_accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average='macro')
    
    return {
        'loss': total_loss / max(len(loader), 1),
        'accuracy': accuracy,
        'balanced_accuracy': balanced_acc,
        'f1_score': f1
    }

def evaluate(model, loader, criterion, device, phase="Val", rank=0):
    model.eval()
    total_loss = 0
    all_preds = []
    all_labels = []
    
    # Stage-specific tracking
    s1_preds, s1_labels = [], []
    s2_preds, s2_labels = [], []
    s3a_preds, s3a_labels = [], []
    s3b_preds, s3b_labels = [], []
    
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
                
                edge_attr = batch.edge_attr if hasattr(batch, 'edge_attr') else None
                
                outputs = model(
                    batch.x_radiomics,
                    batch.x_anatcl,
                    batch.edge_index,
                    edge_attr,
                    batch.batch,
                    return_all_stages=True
                )
                
                loss, _ = criterion(outputs, batch.y)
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
    
    accuracy = accuracy_score(all_labels, all_preds)
    balanced_acc = balanced_accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average='macro')
    
    s1_acc = accuracy_score(s1_labels, s1_preds) if s1_labels else 0.0
    s2_acc = accuracy_score(s2_labels, s2_preds) if s2_labels else 0.0
    s3a_acc = accuracy_score(s3a_labels, s3a_preds) if s3a_labels else 0.0
    s3b_acc = accuracy_score(s3b_labels, s3b_preds) if s3b_labels else 0.0
    
    per_class_acc = []
    for class_id in range(5):
        mask = np.array(all_labels) == class_id
        if mask.sum() > 0:
            acc = accuracy_score(np.array(all_labels)[mask], np.array(all_preds)[mask])
        else:
            acc = 0.0
        per_class_acc.append(acc)
    
    return {
        'loss': total_loss / max(len(loader), 1),
        'accuracy': accuracy,
        'balanced_accuracy': balanced_acc,
        'f1_score': f1,
        'per_class_accuracy': per_class_acc,
        's1_acc': s1_acc,
        's2_acc': s2_acc,
        's3a_acc': s3a_acc,
        's3b_acc': s3b_acc,
        'all_preds': all_preds,
        'all_labels': all_labels
    }

# ==================== MAIN WORKER ====================
def train_worker(rank, world_size, args):
    try:
        if not setup_ddp(rank, world_size):
            return
        
        device = torch.device(f'cuda:{rank}')
        is_main = (rank == 0)
        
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
            
        for epoch in range(args.epochs):
            train_sampler.set_epoch(epoch)
            dist.barrier()
            
            train_metrics = train_epoch(model, train_loader, criterion, optimizer, scheduler, device, rank)
            val_metrics = evaluate(model, val_loader, criterion, device, "Val", rank)
                
            if is_main:
                print(f"\nEpoch {epoch+1}/{args.epochs}")
                print(f"Train: Loss={train_metrics['loss']:.4f} | Acc={train_metrics['accuracy']:.4f} | BalAcc={train_metrics['balanced_accuracy']:.4f} | F1={train_metrics['f1_score']:.4f}")
                print(f"Val:   Loss={val_metrics['loss']:.4f} | Acc={val_metrics['accuracy']:.4f} | BalAcc={val_metrics['balanced_accuracy']:.4f} | F1={val_metrics['f1_score']:.4f}")
                
                print(f"\n🎯 Stage Performance:")
                print(f"  Stage 1 (Normal/Abnormal): {val_metrics['s1_acc']:.4f}")
                print(f"  Stage 2 (Early/Late): {val_metrics['s2_acc']:.4f}")
                print(f"  Stage 3a (Preclin/MCI): {val_metrics['s3a_acc']:.4f}")
                print(f"  Stage 3b (AD/VaD): {val_metrics['s3b_acc']:.4f}")
                    
                print(f"\n📊 Per-Class Accuracy:")
                for i, (name, acc) in enumerate(zip(CLASS_NAMES, val_metrics['per_class_accuracy'])):
                    status = "✓" if acc > 0.2 else "✗"
                    print(f"  {status} {name:<12}: {acc:.4f}")
                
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
        
        test_metrics = evaluate(model, test_loader, criterion, device, "Test", rank)
        
        if is_main:
            print(f"\n🎓 Test Results:")
            print(f"  Accuracy: {test_metrics['accuracy']:.4f}")
            print(f"  Balanced Accuracy: {test_metrics['balanced_accuracy']:.4f}")
            print(f"  F1 Score: {test_metrics['f1_score']:.4f}")
            print(f"\nPer-Class:")
            for i, (name, acc) in enumerate(zip(CLASS_NAMES, test_metrics['per_class_accuracy'])):
                print(f"  {name}: {acc:.4f}")
            
            print(f"\n{classification_report(test_metrics['all_labels'], test_metrics['all_preds'], target_names=CLASS_NAMES, digits=4, zero_division=0)}")
            
            with open(os.path.join(args.output_dir, 'test_results.json'), 'w') as f:
                json.dump({
                    'test_accuracy': float(test_metrics['accuracy']),
                    'test_balanced_accuracy': float(test_metrics['balanced_accuracy']),
                    'test_f1_score': float(test_metrics['f1_score']),
                    'per_class_accuracy': [float(x) for x in test_metrics['per_class_accuracy']]
                }, f, indent=2)
            
            print(f"\n✅ Training complete! Results saved to {args.output_dir}")
        
        dist.barrier()
        
    except Exception as e:
        print(f"[Rank {rank}] Error: {e}")
        import traceback
        traceback.print_exc()
    finally:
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
    parser.add_argument('--patience', type=int, default=30)  # Increased patience
    parser.add_argument('--world_size', type=int, default=None)
    
    args = parser.parse_args()
    
    if args.world_size is None:
        args.world_size = torch.cuda.device_count()
    
    print(f"\n{'='*80}")
    print("SIMPLE BALANCED HIERARCHICAL GAT")
    print(f"{'='*80}")
    print(f"GPUs: {args.world_size}")
    print(f"Epochs: {args.epochs}")
    print(f"Strategy: Oversample ALL classes + Equal stage weighting")
    print(f"{'='*80}\n")
    
    mp.spawn(train_worker, args=(args.world_size, args), nprocs=args.world_size, join=True)

if __name__ == "__main__":
    main()