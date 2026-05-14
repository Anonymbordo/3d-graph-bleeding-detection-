"""
GAT model tanımı — Colab'daki training ile birebir aynı.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, global_mean_pool


class BleedingGNN(nn.Module):
    """
    3D Graph Detection model.
    Anatomik organlar = node'lar, kNN = edge'ler.
    Multi-label graph-level classification.
    """
    def __init__(self, in_dim=9, hidden_dim=64, n_labels=9, conv_type='gat', dropout=0.3):
        super().__init__()
        self.conv_type = conv_type
        
        # GAT için sabit kalalım (demo'da en iyi mimari)
        self.conv1 = GATConv(in_dim, hidden_dim, heads=4, concat=False, dropout=dropout)
        self.conv2 = GATConv(hidden_dim, hidden_dim, heads=4, concat=False, dropout=dropout)
        self.conv3 = GATConv(hidden_dim, hidden_dim, heads=4, concat=False, dropout=dropout)
        
        self.bn1 = nn.BatchNorm1d(hidden_dim)
        self.bn2 = nn.BatchNorm1d(hidden_dim)
        self.bn3 = nn.BatchNorm1d(hidden_dim)
        self.dropout = dropout
        
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, n_labels),
        )
    
    def forward(self, x, edge_index, batch):
        x = self.conv1(x, edge_index)
        x = self.bn1(x)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        
        x = self.conv2(x, edge_index)
        x = self.bn2(x)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        
        x = self.conv3(x, edge_index)
        x = self.bn3(x)
        x = F.relu(x)
        
        g = global_mean_pool(x, batch)
        return self.classifier(g)


def load_model(model_path='model.pt', metadata_path='model_metadata.json', device='cpu'):
    """Model + metadata yükle"""
    import json
    
    with open(metadata_path, 'r') as f:
        metadata = json.load(f)
    
    model = BleedingGNN(
        in_dim=len(metadata['feature_cols']),
        hidden_dim=64,
        n_labels=len(metadata['target_cols']),
        conv_type='gat'
    ).to(device)
    
    state_dict = torch.load(model_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()
    
    return model, metadata


if __name__ == '__main__':
    # Test
    import torch
    
    device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    print(f"Device: {device}")
    
    model, meta = load_model(device=device)
    print(f"✓ Model yüklendi")
    print(f"  Best architecture: {meta['best_architecture']}")
    print(f"  Best AUC: {meta['best_extravasation_auc']:.3f}")
    print(f"  Target cols: {meta['target_cols']}")
    print(f"  Feature dim: {len(meta['feature_cols'])}")
    
    # Parametre sayısı
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  Parameters: {n_params:,}")