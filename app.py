"""
Streamlit demo: 3D Graph Detection for Pre-Hospital Bleeding Detection
"""
import streamlit as st
import torch
import numpy as np
from pathlib import Path

from model_def import load_model
from inference import predict_patient
from visualize import (
    render_slice_with_overlay, render_3d_graph,
    get_organ_risk, risk_to_color
)


# =============================================================
# CONFIG
# =============================================================
st.set_page_config(
    page_title="3D Graph Bleeding Detection",
    page_icon="🩺",
    layout="wide",
)

DEMO_DIR = Path("demo_package")
PATIENT_IDS = sorted([d.name for d in DEMO_DIR.iterdir() if d.is_dir()])

# Patient açıklamaları
PATIENT_INFO = {
    "64091": {
        "title": "Hasta 64091 — Aktif Kanama + Dalak Yaralanması",
        "desc": "Pilot vaka. Ekstravazasyon ve ciddi splenik yaralanma var.",
        "color": "#dc2626",
    },
    "10937": {
        "title": "Hasta 10937 — Karaciğer Yaralanması",
        "desc": "Ciddi karaciğer yaralanması, kanama yok.",
        "color": "#f59e0b",
    },
    "10005": {
        "title": "Hasta 10005 — Sağlıklı Kontrol",
        "desc": "Yaralanması olmayan kontrol hastası (pelvik CT, kısmi).",
        "color": "#16a34a",
    },
}


# =============================================================
# MODEL YÜKLE (cache)
# =============================================================
@st.cache_resource
def get_model():
    device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    model, metadata = load_model(device=device)
    return model, metadata, device


@st.cache_data
def get_prediction(patient_id):
    """Bir hasta için tahmin (cache'li)"""
    model, metadata, device = get_model()
    patient_dir = DEMO_DIR / patient_id
    result = predict_patient(str(patient_dir), model, metadata, device=device)
    return result


# =============================================================
# UI
# =============================================================
st.title("🩺 3D Graph Detection for Bleeding Localization")
st.markdown(
    "**Hastane öncesi iç kanama tespiti** | "
    "RSNA 2023 Abdominal Trauma Detection | "
    "GAT-based Graph Neural Network"
)

# === SOL PANEL: Hasta seçici + ayarlar ===
with st.sidebar:
    st.header("⚙️ Demo Kontrol")
    
    patient_id = st.selectbox(
        "Hasta seç",
        PATIENT_IDS,
        format_func=lambda x: f"#{x}"
    )
    
    info = PATIENT_INFO.get(patient_id, {})
    if info:
        st.markdown(f"### {info['title']}")
        st.caption(info['desc'])
    
    st.divider()
    
    # Slice + axis ayarları
    axis = st.radio(
        "Görüntüleme ekseni",
        options=[0, 1, 2],
        format_func=lambda x: ["Axial (üst-alt)", "Coronal (ön-arka)", "Sagittal (yan)"][x],
        index=0,
    )
    
    overlay_alpha = st.slider("Overlay opaklığı", 0.0, 1.0, 0.4, 0.05)
    
    st.divider()
    st.markdown("### 📊 Model Bilgisi")
    _, metadata, _ = get_model()
    st.metric("Mimari", metadata['best_architecture'].upper())
    st.metric("Best AUC (Val)", f"{metadata['best_extravasation_auc']:.3f}")
    st.caption(f"Train: {metadata['n_train']} | Val: {metadata['n_val']}")


# === ANA İÇERİK ===
with st.spinner(f"Hasta #{patient_id} yükleniyor + model inference..."):
    result = get_prediction(patient_id)

# === ÜST METRİKLER ===
col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("CT Boyutu", f"{result['ct'].shape}")
with col2:
    st.metric("Organ Sayısı", len(result['organ_names']))
with col3:
    st.metric("Graph Edges", result['graph'].edge_index.shape[1])
with col4:
    risk_overall = result['predictions'].get('any_injury', 0)
    st.metric("Genel Yaralanma Riski", f"{risk_overall:.2%}")


# === SEKMELER ===
tab1, tab2, tab3 = st.tabs(["🖼️ CT Overlay", "🌐 3D Graph", "📋 Detay"])


# --- TAB 1: CT slice viewer ---
with tab1:
    col_main, col_pred = st.columns([2, 1])
    
    with col_main:
        ct_shape = result['ct'].shape
        max_slice = ct_shape[axis] - 1
        default_slice = max_slice // 2
        
        slice_idx = st.slider(
            f"Slice (axis={axis})",
            min_value=0,
            max_value=max_slice,
            value=default_slice,
            key=f"slice_{patient_id}_{axis}",
        )
        
        fig = render_slice_with_overlay(
            result['ct'], result['masks'],
            result['organ_names'], result['predictions'],
            slice_idx=slice_idx, axis=axis, alpha=overlay_alpha,
        )
        st.pyplot(fig)
    
    with col_pred:
        st.markdown("### 🎯 Tahminler vs Gerçek")
        st.caption("Yeşil = doğru tahmin, Kırmızı = yanlış")
        
        target_cols = metadata['target_cols']
        for col in target_cols:
            pred = result['predictions'].get(col, 0)
            truth = result['labels'].get(col, 0)
            pred_label = 1 if pred > 0.5 else 0
            correct = (pred_label == truth)
            
            emoji = "✅" if correct else "❌"
            truth_str = "VAR" if truth == 1 else "yok"
            pred_str = "VAR" if pred_label == 1 else "yok"
            
            # Renkli bar
            bar_color = "#dc2626" if pred > 0.5 else "#16a34a"
            
            st.markdown(
                f"**{col.replace('_', ' ').title()}**  \n"
                f"{emoji} Tahmin: `{pred:.3f}` ({pred_str}) | Gerçek: `{truth_str}`"
            )
            st.progress(pred, text="")


# --- TAB 2: 3D Graph ---
with tab2:
    st.markdown("### 🌐 Anatomik Graph (3D)")
    st.caption("Her küre = anatomik organ. Renk = risk skoru. Çizgi = kNN komşuluk.")
    
    fig3d = render_3d_graph(
        result['centroids'], result['organ_names'],
        result['predictions'], result['graph']
    )
    st.plotly_chart(fig3d, use_container_width=True)


# --- TAB 3: Detay ---
with tab3:
    col_l, col_r = st.columns(2)
    
    with col_l:
        st.markdown("### 📋 Node Bilgileri (Organlar)")
        import pandas as pd
        node_df = pd.DataFrame({
            'organ': result['organ_names'],
            'risk_score': [get_organ_risk(o, result['predictions']) for o in result['organ_names']],
        })
        node_df = node_df.sort_values('risk_score', ascending=False)
        st.dataframe(node_df, use_container_width=True, hide_index=True)
    
    with col_r:
        st.markdown("### 🩺 Ground Truth Labels")
        labels_df = pd.DataFrame([
            {'label': k, 'value': v}
            for k, v in result['labels'].items()
            if k not in ('patient_id', 'series_id', 'selection_reason')
        ])
        st.dataframe(labels_df, use_container_width=True, hide_index=True)
    
    st.divider()
    st.markdown("### ⚙️ Model Mimarisi")
    st.code(f"""
GAT (Graph Attention Network)
  • 3 GATConv layer (heads=4, concat=False)
  • Hidden dim: 64
  • Dropout: 0.3
  • Global mean pooling → multi-label classifier head
  • Parameters: 41,929
  
Eğitim:
  • Dataset: {metadata['n_train']} train + {metadata['n_val']} val hasta
  • Class-weighted BCE loss
  • Cosine annealing LR schedule
  • Best epoch checkpoint
""")


# === FOOTER ===
st.divider()
st.caption(
    "🩺 **3D Graph Bleeding Detection** | "
    "Murathan Dede @ Ostim Teknik Üniversitesi | "
    "Powered by PyTorch Geometric + Streamlit"
)
