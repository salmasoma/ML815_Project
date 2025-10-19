#!/usr/bin/env python3
"""
Graph Generation Script for ML815 Project
Generates and saves graph structures for train/val/test splits

Features:
- Standard scaling of radiomics features using StandardScaler
- First 2 columns (scan_id, patient_id) are excluded at dataset level
- Patient-based splitting to avoid data leakage
- Saves scaler for later use in inference
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..', 'NeuroPath', 'src'))

import argparse
import random
import numpy as np
import torch
import yaml
import pickle
import pandas as pd
from torch.utils.data import DataLoader
from torch_geometric.data import Data, Batch
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from collections import Counter
from neuro_path.data.dataset import NeuroPathDataset
from tqdm import tqdm

CLASS_NAMES = ["CTL", "Preclinical", "MCI", "AD", "VaD"]


class GraphDataset:
    """Custom dataset class for pre-generated graphs."""
    
    def __init__(self, graphs, labels, metadata):
        self.graphs = graphs
        self.labels = labels
        self.metadata = metadata
    
    def __len__(self):
        return len(self.graphs)
    
    def __getitem__(self, idx):
        return self.graphs[idx]


def generate_graphs(config_path, data_index_csv, output_dir):
    """
    Generate and save graph structures for train/val/test splits.
    
    Args:
        config_path: Path to configuration file
        data_index_csv: Path to data index CSV
        output_dir: Directory to save generated graphs
    """
    
    # Load config
    with open(config_path, 'r') as f:
        cfg = yaml.safe_load(f)
    
    # Set seed for reproducibility
    random.seed(cfg['seed'])
    np.random.seed(cfg['seed'])
    torch.manual_seed(cfg['seed'])
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg['seed'])
    
    print("GRAPH GENERATION FOR ML815 PROJECT")
    print("=" * 60)
    print(f"Config: {config_path}")
    print(f"Dataset: {data_index_csv}")
    print(f"Output: {output_dir}")
    print("=" * 60)
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Load dataset
    print("\nLoading dataset...")
    dataset = NeuroPathDataset(
        index_csv=data_index_csv,
        radiomics_global_csv=cfg['data']['radiomics_csv'],
        dwi_matrix_csv=cfg['data']['dwi_matrix_csv'],
        anatcl_dim=cfg['anatcl_dim'],
        radiomics_dim=cfg['radiomics_dim']
    )
    
    # Load radiomics CSV for scaling
    print("Loading radiomics CSV for scaling...")
    radiomics_df = pd.read_csv(cfg['data']['radiomics_csv'])
    print(f"Loaded radiomics CSV with shape: {radiomics_df.shape}")
    
    # Extract radiomics feature columns (exclude first 2 columns and any label columns)
    # First 2 columns are typically scan_id and patient_id - keep them as-is
    feature_columns = radiomics_df.columns[2:].tolist()  # Skip first 2 columns
    # Remove label column if it exists
    if 'label' in feature_columns:
        feature_columns.remove('label')
    
    radiomics_features = radiomics_df[feature_columns].values
    
    print(f"Radiomics features shape: {radiomics_features.shape}")
    print(f"Number of feature columns to scale: {len(feature_columns)}")
    print(f"First 2 columns kept as-is: {radiomics_df.columns[:2].tolist()}")
    
    # Initialize StandardScaler
    scaler = StandardScaler()
    
    # Fit scaler on all radiomics data (we'll apply it later per sample)
    print("Fitting StandardScaler on radiomics features...")
    scaler.fit(radiomics_features)
    
    print(f"Scaler fitted. Mean shape: {scaler.mean_.shape}, Scale shape: {scaler.scale_.shape}")
    
    # Check the actual dataset structure by examining a sample
    print("Checking dataset radiomics structure...")
    sample_data = dataset[0]
    print(f"Dataset radiomics shape: {sample_data.x_radiomics.shape}")
    print(f"Expected features to scale: {len(feature_columns)}")
    print(f"Actual dataset features: {sample_data.x_radiomics.shape[1]}")
    
    # Verify that the dataset radiomics matches our expected feature count
    if sample_data.x_radiomics.shape[1] != len(feature_columns):
        print(f"WARNING: Dataset radiomics features ({sample_data.x_radiomics.shape[1]}) don't match CSV features ({len(feature_columns)})")
        print("This suggests the dataset already processes radiomics data differently.")
    
    # Filter out patients with missing data
    print("Filtering out patients with missing data...")
    valid_indices = []
    skipped_patients = []
    
    for i in range(len(dataset)):
        try:
            # Try to access the data to check if it's complete
            data = dataset[i]
            valid_indices.append(i)
        except (KeyError, FileNotFoundError, ValueError) as e:
            # Skip patients with missing data
            row = dataset.index_df.iloc[i]
            scan_id = str(row["scan_id"])
            patient_id = str(row["patient_id"])
            skipped_patients.append({
                'scan_id': scan_id,
                'patient_id': patient_id,
                'error': str(e)
            })
            print(f"  Skipping {scan_id} (patient: {patient_id}): {str(e)}")
    
    print(f"Skipped {len(skipped_patients)} patients with missing data")
    print(f"Valid patients: {len(valid_indices)}")
    
    # Create filtered dataset
    if len(valid_indices) == 0:
        raise ValueError("No valid patients found after filtering missing data")
    
    labels = [dataset[i].y.item() for i in valid_indices]
    patient_ids = [dataset[i].meta["patient_id"] for i in valid_indices]
    
    print(f"Loaded {len(valid_indices)} valid samples (filtered from {len(dataset)} total)")
    
    # Show distribution
    print("\nClass distribution:")
    for i, name in enumerate(CLASS_NAMES):
        count = labels.count(i)
        print(f"  {name}: {count} samples")
    
    # Split by patient (no data leakage)
    print("\nSplitting by patient (70/15/15)...")
    gss = GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=cfg['seed'])
    train_idx, temp_idx = next(gss.split(np.arange(len(valid_indices)), groups=patient_ids))
    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=cfg['seed'])
    val_idx, test_idx = next(gss2.split(temp_idx, groups=np.array(patient_ids)[temp_idx]))
    val_idx = temp_idx[val_idx]
    test_idx = temp_idx[test_idx]
    
    # Convert back to original dataset indices
    train_idx = [valid_indices[i] for i in train_idx]
    val_idx = [valid_indices[i] for i in val_idx]
    test_idx = [valid_indices[i] for i in test_idx]
    
    # Create splits
    train_data = [dataset[i] for i in train_idx]
    val_data = [dataset[i] for i in val_idx]
    test_data = [dataset[i] for i in test_idx]
    
    print(f"  Train: {len(train_data)} samples")
    print(f"  Val: {len(val_data)} samples")
    print(f"  Test: {len(test_data)} samples")
    
    # Show train distribution
    train_labels = [labels[i] for i in train_idx]
    print("\nTraining set distribution:")
    for i, name in enumerate(CLASS_NAMES):
        count = train_labels.count(i)
        print(f"  {name}: {count} samples")
    
    # Process and save each split
    splits = {
        'train': (train_data, train_idx),
        'val': (val_data, val_idx),
        'test': (test_data, test_idx)
    }
    
    for split_name, (split_data, split_idx) in splits.items():
        print(f"\nProcessing {split_name} split...")
        
        # Extract graph data
        graphs = []
        split_labels = []
        split_metadata = []
        
        for i, data in enumerate(tqdm(split_data, desc=f"Processing {split_name}")):
            # Apply scaling to radiomics features
            x_radiomics_np = data.x_radiomics.numpy()
            
            # Scale all radiomics features (dataset already has first 2 columns removed)
            x_radiomics_scaled = scaler.transform(x_radiomics_np)
            x_radiomics_scaled = torch.tensor(x_radiomics_scaled, dtype=torch.float32)
            
            # Create graph data structure
            graph_data = {
                'x_radiomics': x_radiomics_scaled,
                'x_anatcl': data.x_anatcl,
                'edge_index': data.edge_index,
                'edge_attr': data.edge_attr,
                'y': data.y,
                'meta': data.meta
            }
            
            graphs.append(graph_data)
            split_labels.append(data.y.item())
            split_metadata.append(data.meta)
        
        # Save graphs
        graph_file = os.path.join(output_dir, f'{split_name}_graphs.pkl')
        with open(graph_file, 'wb') as f:
            pickle.dump(graphs, f)
        
        # Save labels
        labels_file = os.path.join(output_dir, f'{split_name}_labels.pkl')
        with open(labels_file, 'wb') as f:
            pickle.dump(split_labels, f)
        
        # Save metadata
        metadata_file = os.path.join(output_dir, f'{split_name}_metadata.pkl')
        with open(metadata_file, 'wb') as f:
            pickle.dump(split_metadata, f)
        
        print(f"Saved {len(graphs)} graphs to {graph_file}")
        print(f"Saved labels to {labels_file}")
        print(f"Saved metadata to {metadata_file}")
        
        # Show split distribution
        print(f"\n{split_name.capitalize()} distribution:")
        for i, name in enumerate(CLASS_NAMES):
            count = split_labels.count(i)
            print(f"  {name}: {count} samples")
    
    # Save split indices for reference
    split_indices = {
        'train_idx': train_idx,
        'val_idx': val_idx,
        'test_idx': test_idx,
        'patient_ids': patient_ids,
        'all_labels': labels
    }
    
    indices_file = os.path.join(output_dir, 'split_indices.pkl')
    with open(indices_file, 'wb') as f:
        pickle.dump(split_indices, f)
    
    print(f"\nSaved split indices to {indices_file}")
    
    # Save configuration for reference
    config_file = os.path.join(output_dir, 'config.yaml')
    with open(config_file, 'w') as f:
        yaml.dump(cfg, f, default_flow_style=False)
    
    print(f"Saved config to {config_file}")
    
    # Save scaler for later use
    scaler_file = os.path.join(output_dir, 'radiomics_scaler.pkl')
    with open(scaler_file, 'wb') as f:
        pickle.dump(scaler, f)
    
    print(f"Saved radiomics scaler to {scaler_file}")
    
    # Create summary
    summary = {
        'total_samples_original': len(dataset),
        'total_samples_valid': len(valid_indices),
        'skipped_samples': len(skipped_patients),
        'train_samples': len(train_data),
        'val_samples': len(val_data),
        'test_samples': len(test_data),
        'skipped_patients': skipped_patients,
        'scaling_info': {
            'scaler_type': 'StandardScaler',
            'radiomics_features_scaled': True,
            'feature_count': len(feature_columns),
            'columns_scaled': 'all radiomics features (dataset already excludes first 2 columns)',
            'scaler_fitted_on_all_data': True
        },
        'class_distribution': {
            'total': {name: labels.count(i) for i, name in enumerate(CLASS_NAMES)},
            'train': {name: train_labels.count(i) for i, name in enumerate(CLASS_NAMES)},
            'val': {name: [labels[i] for i in val_idx].count(i) for i, name in enumerate(CLASS_NAMES)},
            'test': {name: [labels[i] for i in test_idx].count(i) for i, name in enumerate(CLASS_NAMES)}
        },
        'config': cfg
    }
    
    summary_file = os.path.join(output_dir, 'generation_summary.yaml')
    with open(summary_file, 'w') as f:
        yaml.dump(summary, f, default_flow_style=False)
    
    print(f"Saved summary to {summary_file}")
    
    print(f"\n{'='*60}")
    print("GRAPH GENERATION COMPLETED!")
    print(f"{'='*60}")
    print(f"All files saved to: {output_dir}")
    print(f"\nSummary:")
    print(f"  Original samples: {len(dataset)}")
    print(f"  Valid samples: {len(valid_indices)}")
    print(f"  Skipped samples: {len(skipped_patients)}")
    print(f"  Train samples: {len(train_data)}")
    print(f"  Val samples: {len(val_data)}")
    print(f"  Test samples: {len(test_data)}")
    print("\nGenerated files:")
    print("  - train_graphs.pkl, train_labels.pkl, train_metadata.pkl")
    print("  - val_graphs.pkl, val_labels.pkl, val_metadata.pkl")
    print("  - test_graphs.pkl, test_labels.pkl, test_metadata.pkl")
    print("  - split_indices.pkl")
    print("  - radiomics_scaler.pkl")
    print("  - config.yaml")
    print("  - generation_summary.yaml")
    
    return output_dir


def main():
    parser = argparse.ArgumentParser(description='Generate graphs for ML815 Project')
    parser.add_argument('--config', required=True, help='Path to config file')
    parser.add_argument('--data_index_csv', required=True, help='Path to index CSV')
    parser.add_argument('--output_dir', required=True, help='Output directory for graphs')
    
    args = parser.parse_args()
    
    generate_graphs(
        config_path=args.config,
        data_index_csv=args.data_index_csv,
        output_dir=args.output_dir
    )


if __name__ == "__main__":
    main()
