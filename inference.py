"""
Bir hastanın CT + segmentation klasöründen graph oluşturup model'e tahmin yaptırır.
demo_package/<patient_id>/ yapısını okur.
"""
import json
from pathlib import Path

import numpy as np
import torch
import nibabel as nib
from scipy.spatial.distance import cdist
from torch_geometric.data import Data, Batch


# Feature column sırası — training ile aynı olmak ZORUNDA
FEATURE_COLS = [
    "voxel_count",
    "hu_mean",
    "hu_std",
    "hu_min",
    "hu_max",
    "centroid_0",
    "centroid_1",
    "centroid_2",
    "hyperdense_ratio",
]


def load_patient(patient_dir):
    """
    Bir hastanın klasöründen CT, segmentations, labels'ı yükle.
    
    Returns:
        ct: 3D numpy array (HU)
        masks: {organ_name: 3D bool mask}
        labels: dict
    """
    patient_dir = Path(patient_dir)
    
    # CT
    ct_path = patient_dir / "ct.nii.gz"
    ct_img = nib.load(str(ct_path))
    ct = ct_img.get_fdata(dtype=np.float32)
    
    # Segmentation maskeleri
    seg_dir = patient_dir / "segmentations"
    masks = {}
    for mask_file in sorted(seg_dir.glob("*.nii.gz")):
        organ = mask_file.name.replace(".nii.gz", "")
        mask_data = nib.load(str(mask_file)).get_fdata() > 0
        if mask_data.shape == ct.shape:
            masks[organ] = mask_data
    
    # Labels
    with open(patient_dir / "labels.json") as f:
        labels = json.load(f)
    
    return ct, masks, labels


def extract_node_features(ct, masks):
    """
    Her organ için 9 boyutlu node feature vektörü çıkar.
    
    Returns:
        organ_names: list of strings
        features: numpy array [N_organs, 9]
        centroids: numpy array [N_organs, 3]
    """
    organ_names = []
    features = []
    centroids = []
    
    for organ, mask in masks.items():
        voxel_count = int(mask.sum())
        if voxel_count < 100:
            continue
        
        values = ct[mask]
        coords = np.argwhere(mask)
        centroid = coords.mean(axis=0)
        
        feat = [
            float(voxel_count),
            float(values.mean()),
            float(values.std()),
            float(values.min()),
            float(values.max()),
            float(centroid[0]),
            float(centroid[1]),
            float(centroid[2]),
            float(np.mean(values > 70)),
        ]
        
        organ_names.append(organ)
        features.append(feat)
        centroids.append(centroid)
    
    return organ_names, np.array(features), np.array(centroids)


def build_graph(features, centroids, feat_mean, feat_std, k=6):
    """
    Node features + kNN edges → PyG Data object
    Training ile aynı normalizasyon uygulanır.
    """
    # Normalize
    features_norm = (features - feat_mean) / (feat_std + 1e-6)
    x = torch.tensor(features_norm, dtype=torch.float)
    
    # kNN edges (3D centroid distance)
    n = len(centroids)
    if n < 2:
        edge_index = torch.zeros((2, 0), dtype=torch.long)
    else:
        dist = cdist(centroids, centroids)
        k_use = min(k, n - 1)
        edges = []
        for i in range(n):
            neighbors = np.argsort(dist[i])[1:k_use+1]
            for j in neighbors:
                edges.append((i, int(j)))
        edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
    
    return Data(x=x, edge_index=edge_index)


def predict_patient(patient_dir, model, metadata, device='cpu'):
    """
    Tek hasta için inference yap.
    
    Returns:
        result: dict {
            'organ_names': [...],
            'centroids': numpy [N, 3],
            'masks': {organ: bool mask},
            'ct': numpy 3D,
            'labels': ground truth dict,
            'predictions': {label: probability},
            'graph': PyG Data,
        }
    """
    ct, masks, labels = load_patient(patient_dir)
    
    organ_names, features, centroids = extract_node_features(ct, masks)
    
    feat_mean = np.array(metadata['feature_mean'])
    feat_std = np.array(metadata['feature_std'])
    target_cols = metadata['target_cols']
    
    graph = build_graph(features, centroids, feat_mean, feat_std)
    
    # Inference
    batch = Batch.from_data_list([graph]).to(device)
    model.eval()
    with torch.no_grad():
        logits = model(batch.x, batch.edge_index, batch.batch)
        probs = torch.sigmoid(logits).cpu().numpy().flatten()
    
    predictions = {col: float(probs[i]) for i, col in enumerate(target_cols)}
    
    return {
        'organ_names': organ_names,
        'centroids': centroids,
        'masks': masks,
        'ct': ct,
        'labels': labels,
        'predictions': predictions,
        'graph': graph,
    }


if __name__ == '__main__':
    # Test
    import torch
    from model_def import load_model
    
    device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    print(f"Device: {device}\n")
    
    print("Model yükleniyor...")
    model, metadata = load_model(device=device)
    
    # 3 hastayı tek tek test et
    for pid in ['64091', '10937', '10005']:
        patient_dir = f"demo_package/{pid}"
        print(f"\n{'='*60}")
        print(f"HASTA {pid}")
        print(f"{'='*60}")
        
        result = predict_patient(patient_dir, model, metadata, device=device)
        
        print(f"  Organ sayısı: {len(result['organ_names'])}")
        print(f"  CT shape: {result['ct'].shape}")
        print(f"  Graph nodes: {result['graph'].x.shape[0]}")
        print(f"  Graph edges: {result['graph'].edge_index.shape[1]}")
        
        print(f"\n  TAHMİNLER vs GERÇEK:")
        for label, prob in result['predictions'].items():
            truth = result['labels'].get(label, 0)
            pred = 1 if prob > 0.5 else 0
            mark = "✓" if pred == truth else "✗"
            print(f"    {label:25s}: pred={prob:.3f} truth={truth}  {mark}")