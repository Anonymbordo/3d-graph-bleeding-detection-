"""
Görselleştirme fonksiyonları:
- CT slice + organ overlay (YOLO benzeri)
- 3D Plotly graph rendering
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import plotly.graph_objects as go
from matplotlib.colors import LinearSegmentedColormap


# Organ → tahmin label eşleştirmesi
ORGAN_TO_LABEL = {
    'liver': ['liver_low', 'liver_high'],
    'spleen': ['spleen_low', 'spleen_high'],
    'kidney_left': ['kidney_low', 'kidney_high'],
    'kidney_right': ['kidney_low', 'kidney_high'],
    'small_bowel': ['bowel_injury'],
    'colon': ['bowel_injury'],
    'aorta': ['extravasation_injury'],
    'inferior_vena_cava': ['extravasation_injury'],
}


def get_organ_risk(organ_name, predictions):
    """Bir organın risk skoru: ilgili label'ların max'ı"""
    related = ORGAN_TO_LABEL.get(organ_name, [])
    if not related:
        return 0.0
    return max(predictions.get(label, 0) for label in related)


def risk_to_color(risk):
    """Risk skoru → RGB tuple (yeşil → sarı → kırmızı)"""
    if risk < 0.4:
        # Yeşil
        return (0.2, 0.8, 0.2)
    elif risk < 0.5:
        # Sarı-yeşil
        t = (risk - 0.4) / 0.1
        return (0.2 + t * 0.8, 0.8, 0.2)
    elif risk < 0.6:
        # Sarı-turuncu
        t = (risk - 0.5) / 0.1
        return (1.0, 0.8 - t * 0.4, 0.2)
    else:
        # Kırmızı
        t = min((risk - 0.6) / 0.3, 1.0)
        return (1.0, 0.4 - t * 0.4, 0.2)


def normalize_ct_for_display(ct_slice, window_center=40, window_width=400):
    """
    HU değerlerini görüntüleme için 0-1 aralığına normalize et.
    Default: yumuşak doku penceresi (W:400, L:40).
    """
    low = window_center - window_width / 2
    high = window_center + window_width / 2
    clipped = np.clip(ct_slice, low, high)
    normalized = (clipped - low) / (high - low)
    return normalized


def render_slice_with_overlay(ct, masks, organ_names, predictions, slice_idx, axis=0, alpha=0.4):
    """
    Bir CT slice üzerine organ maskelerini renkli overlay olarak çiz.
    
    Args:
        ct: 3D numpy array
        masks: {organ_name: 3D bool mask}
        organ_names: list of organs that have features
        predictions: model tahminleri
        slice_idx: hangi slice
        axis: 0=axial, 1=coronal, 2=sagittal
        alpha: overlay opacity
    
    Returns:
        matplotlib figure
    """
    # Slice çıkar
    if axis == 0:
        ct_slice = ct[slice_idx, :, :]
    elif axis == 1:
        ct_slice = ct[:, slice_idx, :]
    else:
        ct_slice = ct[:, :, slice_idx]
    
    # Görselleştirme için normalize et
    ct_norm = normalize_ct_for_display(ct_slice)
    
    # RGB image
    rgb = np.stack([ct_norm, ct_norm, ct_norm], axis=-1)
    
    # Her organ için overlay
    for organ in organ_names:
        if organ not in masks:
            continue
        
        mask_3d = masks[organ]
        if axis == 0:
            mask_slice = mask_3d[slice_idx, :, :]
        elif axis == 1:
            mask_slice = mask_3d[:, slice_idx, :]
        else:
            mask_slice = mask_3d[:, :, slice_idx]
        
        if not mask_slice.any():
            continue
        
        # Risk skoru
        risk = get_organ_risk(organ, predictions)
        color = risk_to_color(risk)
        
        # Blend
        for c in range(3):
            rgb[..., c] = np.where(
                mask_slice,
                (1 - alpha) * rgb[..., c] + alpha * color[c],
                rgb[..., c]
            )
    
    # Figure
    fig, ax = plt.subplots(figsize=(10, 10))
    ax.imshow(rgb, cmap='gray')
    ax.axis('off')
    ax.set_title(f"Axis={axis}, Slice={slice_idx}", fontsize=10)
    
    # Legend
    from matplotlib.patches import Patch
    legend_handles = []
    for organ in organ_names:
        if organ in masks:
            risk = get_organ_risk(organ, predictions)
            color = risk_to_color(risk)
            label = f"{organ} ({risk:.2f})"
            legend_handles.append(Patch(facecolor=color, label=label))
    
    if legend_handles:
        ax.legend(handles=legend_handles, loc='upper right', fontsize=8, framealpha=0.8)
    
    plt.tight_layout()
    return fig


def render_3d_graph(centroids, organ_names, predictions, graph):
    """
    3D Plotly graph: organ küreleri + edge'ler.
    
    Returns:
        plotly Figure
    """
    edge_index = graph.edge_index.numpy()
    
    # Edge traces
    edge_x, edge_y, edge_z = [], [], []
    for k in range(edge_index.shape[1]):
        i, j = edge_index[0, k], edge_index[1, k]
        edge_x += [centroids[i][2], centroids[j][2], None]
        edge_y += [centroids[i][1], centroids[j][1], None]
        edge_z += [centroids[i][0], centroids[j][0], None]
    
    edge_trace = go.Scatter3d(
        x=edge_x, y=edge_y, z=edge_z,
        mode='lines',
        line=dict(color='rgba(100,100,100,0.3)', width=2),
        hoverinfo='none',
        showlegend=False,
    )
    
    # Node colors + sizes
    colors = []
    sizes = []
    hover_texts = []
    for i, organ in enumerate(organ_names):
        risk = get_organ_risk(organ, predictions)
        r, g, b = risk_to_color(risk)
        colors.append(f'rgb({int(r*255)},{int(g*255)},{int(b*255)})')
        # Büyük organ = büyük küre (centroid_z'ye göre değil, sabit)
        sizes.append(20 + risk * 25)
        hover_texts.append(f"<b>{organ}</b><br>Risk: {risk:.3f}")
    
    node_trace = go.Scatter3d(
        x=[c[2] for c in centroids],
        y=[c[1] for c in centroids],
        z=[c[0] for c in centroids],
        mode='markers+text',
        marker=dict(
            size=sizes,
            color=colors,
            line=dict(color='black', width=1),
            opacity=0.85,
        ),
        text=organ_names,
        textposition='top center',
        textfont=dict(size=10),
        hovertext=hover_texts,
        hoverinfo='text',
        showlegend=False,
    )
    
    fig = go.Figure(data=[edge_trace, node_trace])
    
    fig.update_layout(
        scene=dict(
            xaxis_title='X (Sagittal)',
            yaxis_title='Y (Coronal)',
            zaxis_title='Z (Axial)',
            aspectmode='data',
            bgcolor='white',
        ),
        margin=dict(l=0, r=0, t=30, b=0),
        height=600,
        showlegend=False,
    )
    
    return fig


if __name__ == '__main__':
    # Test
    import torch
    from model_def import load_model
    from inference import predict_patient
    
    device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    model, metadata = load_model(device=device)
    
    print("64091 için görselleştirme test...")
    result = predict_patient("demo_package/64091", model, metadata, device=device)
    
    # CT slice render test
    ct = result['ct']
    print(f"CT shape: {ct.shape}")
    
    # Orta slice
    mid_slice = ct.shape[0] // 2
    fig = render_slice_with_overlay(
        ct, result['masks'], result['organ_names'],
        result['predictions'], slice_idx=mid_slice, axis=0
    )
    fig.savefig('test_overlay.png', dpi=100, bbox_inches='tight')
    print(f"✓ test_overlay.png kaydedildi (slice {mid_slice})")
    
    # 3D graph
    fig3d = render_3d_graph(
        result['centroids'], result['organ_names'],
        result['predictions'], result['graph']
    )
    fig3d.write_html('test_graph3d.html')
    print(f"✓ test_graph3d.html kaydedildi")
    
    print("\nGörsel test başarılı! İki dosyayı aç ve kontrol et:")
    print("  open test_overlay.png")
    print("  open test_graph3d.html")