# ML815 Project - Hierarchical GAT for Neuroimaging Classification

This project implements a hierarchical Graph Attention Network (GAT) for classifying neuroimaging data into different stages of cognitive decline.

## Project Structure

```
ML815_Project/
├── scripts/
│   ├── generate_graphs.py    # Generate and save graph structures
│   └── train_ddp.py        # Train model with pre-generated graphs
├── configs/
│   └── config.yaml          # Configuration file
├── data/                    # Directory for input data
├── outputs/                 # Directory for outputs and results
└── README.md               # This file
```

## Features

- Hierarchical classification: Normal → Abnormal → Early/Late → Disease-specific
- Graph Attention Network with edge weight integration
- Multi-scale pooling (mean, max, add)
- Graph augmentation techniques
- Modality fusion with learned attention
- Edge weight encoder (scalar → vector)

## Requirements

- Python 3.8+
- PyTorch
- PyTorch Geometric
- scikit-learn
- PyYAML
- tqdm
- numpy

## Usage

### Step 1: Generate Graphs

First, generate and save the graph structures for train/validation/test splits:

```bash
python scripts/generate_graphs.py \
    --config configs/config.yaml \
    --data_index_csv /path/to/data_index.csv \
    --output_dir data/generated_graphs
```

This will create:
- `train_graphs.pkl`, `train_labels.pkl`, `train_metadata.pkl`
- `val_graphs.pkl`, `val_labels.pkl`, `val_metadata.pkl`
- `test_graphs.pkl`, `test_labels.pkl`, `test_metadata.pkl`
- `split_indices.pkl`
- `config.yaml`
- `generation_summary.yaml`

### Step 2: Train Model

Train the hierarchical GAT model using the pre-generated graphs:

```bash
python scripts/train_model.py \
    --graph_dir data/generated_graphs \
    --output_dir outputs/training_results \
    --hidden_dim 320 \
    --num_layers 2 \
    --num_heads 4 \
    --dropout 0.5 \
    --edge_feat_dim 96 \
    --batch_size 16 \
    --epochs 140 \
    --lr 0.0003239994015646357 \
    --weight_decay 1.289470512143485e-05 \
    --augmentation 0.18370652147922933 \
    --pct_start 0.4 \
    --stage_weights 2.0 1.5 1.0 1.0
```

### Configuration

Edit `configs/config.yaml` to set:
- Paths to radiomics and DWI connectivity data
- Feature dimensions
- Model architecture parameters
- Training hyperparameters
- Loss function weights

## Model Architecture

The hierarchical model consists of:

1. **Stage 1**: Normal (CTL) vs Abnormal (Preclinical, MCI, AD, VaD)
2. **Stage 2**: Early (Preclinical, MCI) vs Late (AD, VaD)
3. **Stage 3a**: Preclinical vs MCI
4. **Stage 3b**: AD vs VaD

Each stage uses a GAT encoder with:
- Edge weight encoder
- Multi-head attention
- Residual connections
- Multi-scale pooling

## Output Files

Training produces:
- `best_model.pth`: Best model checkpoint
- `test_results.json`: Test evaluation results
- Training logs and metrics
