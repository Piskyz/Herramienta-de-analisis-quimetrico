import pandas as pd
import numpy as np
import plotly.express as px
import plotly.figure_factory as ff
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, silhouette_samples
from scipy.cluster.hierarchy import dendrogram, linkage, fcluster
import streamlit as st
import plotly.graph_objects as go

def perform_kmeans(data, n_clusters, random_state=42):
    """
    Realiza clustering K-means
    """
    kmeans = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
    cluster_labels = kmeans.fit_predict(data)
    
    return kmeans, cluster_labels

def calculate_silhouette_score(data, cluster_labels):
    """
    Calcula el score de silueta para evaluar clustering
    """
    if len(np.unique(cluster_labels)) > 1:
        score = silhouette_score(data, cluster_labels)
        samples = silhouette_samples(data, cluster_labels)
        return score, samples
    else:
        return 0, np.zeros(len(data))

def plot_silhouette_analysis(data, cluster_labels, palette='viridis'):
    """
    Gráfica de análisis de silueta
    """
    n_clusters = len(np.unique(cluster_labels))
    
    if n_clusters <= 1:
        st.warning("Se necesitan al menos 2 clusters para el análisis de silueta")
        return None
    
    silhouette_avg, sample_silhouette_values = calculate_silhouette_score(data, cluster_labels)
    
    fig = go.Figure()
    
    y_lower = 10
    for i in range(n_clusters):
        ith_cluster_silhouette_values = sample_silhouette_values[cluster_labels == i]
        ith_cluster_silhouette_values.sort()
        
        size_cluster_i = ith_cluster_silhouette_values.shape[0]
        y_upper = y_lower + size_cluster_i
        
        color = px.colors.qualitative.Set1[i % len(px.colors.qualitative.Set1)]
        
        fig.add_trace(go.Scatter(
            x=ith_cluster_silhouette_values,
            y=np.arange(y_lower, y_upper),
            mode='lines',
            line=dict(width=1, color=color),
            fill='tozerox',
            fillcolor=f'rgba{tuple(int(color.lstrip("#")[i:i+2], 16) for i in (0, 2, 4)) + (0.3,)}',
            name=f'Cluster {i}'
        ))
        
        y_lower = y_upper + 10
    
    fig.add_vline(x=silhouette_avg, line_dash="dash", line_color="red", 
                  annotation_text=f"Score promedio: {silhouette_avg:.3f}")
    
    fig.update_layout(
        title="Análisis de Silueta",
        xaxis_title="Coeficiente de Silueta",
        yaxis_title="Etiqueta del Cluster",
        showlegend=True
    )
    
    return fig

def perform_hierarchical_clustering(data, method='ward', metric='euclidean'):
    """
    Realiza clustering jerárquico
    """
    # Usar submuestra para datasets grandes por rendimiento
    if len(data) > 1000:
        st.warning("Usando submuestra de 1000 puntos para dendrograma (rendimiento)")
        indices = np.random.choice(len(data), 1000, replace=False)
        data_sample = data[indices]
    else:
        data_sample = data
        indices = np.arange(len(data))
    
    Z = linkage(data_sample, method=method, metric=metric)
    
    return Z, indices

def plot_dendrogram(Z, labels=None, color_threshold=None, palette='viridis'):
    """
    Crea dendrograma interactivo
    """
    fig = ff.create_dendrogram(Z, orientation='bottom', labels=labels,
                              color_threshold=color_threshold)
    
    fig.update_layout(
        title='Dendrograma - Clustering Jerárquico',
        xaxis_title='Muestras',
        yaxis_title='Distancia',
        width=800,
        height=600
    )
    
    return fig

def plot_cluster_results(pc_df, cluster_labels, palette='viridis', size=8, opacity=0.7):
    """
    Gráfica de clusters en espacio de PCs
    """
    pc_df = pc_df.copy()
    pc_df['Cluster'] = cluster_labels.astype(str)
    
    if len(pc_df.columns) >= 3:
        fig = px.scatter_3d(
            pc_df, x='PC1', y='PC2', z='PC3',
            color='Cluster',
            title='Clusters en Espacio de Componentes Principales',
            color_discrete_sequence=px.colors.qualitative.Set1,
            opacity=opacity
        )
    else:
        fig = px.scatter(
            pc_df, x='PC1', y='PC2',
            color='Cluster',
            title='Clusters en Espacio de Componentes Principales',
            color_discrete_sequence=px.colors.qualitative.Set1,
            opacity=opacity
        )
    
    fig.update_traces(marker=dict(size=size))
    
    return fig