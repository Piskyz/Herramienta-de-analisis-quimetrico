import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

# Configuracion de estilo profesional
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")

def load_and_preprocess_data(file_path):
    """
    Carga y preprocesa datos para PCA
    """
    try:
        if file_path.endswith('.csv'):
            df = pd.read_csv(file_path)
        elif file_path.endswith('.xlsx'):
            df = pd.read_excel(file_path, engine='openpyxl')
        elif file_path.endswith('.xls'):
            df = pd.read_excel(file_path, engine='xlrd')
        else:
            raise ValueError("Formato no soportado")
        
        print(f"Datos cargados: {df.shape[0]} filas, {df.shape[1]} columnas")
        return df
        
    except Exception as e:
        print(f"Error cargando datos: {e}")
        return None

def prepare_data_for_pca(df, exclude_cols=None):
    """
    Prepara datos para analisis PCA
    """
    if exclude_cols is None:
        exclude_cols = []
    
    df_clean = df.copy()
    
    # Identificar columnas numericas
    numeric_cols = [col for col in df_clean.select_dtypes(include=[np.number]).columns 
                   if col not in exclude_cols]
    
    # Identificar columnas categoricas para colorear
    categorical_cols = df_clean.select_dtypes(include=['object', 'category']).columns.tolist()
    
    # Manejar valores faltantes
    df_clean[numeric_cols] = df_clean[numeric_cols].fillna(df_clean[numeric_cols].mean())
    
    # Estandarizar datos
    scaler = StandardScaler()
    df_scaled = df_clean.copy()
    df_scaled[numeric_cols] = scaler.fit_transform(df_scaled[numeric_cols])
    
    print(f"Variables numericas para PCA: {len(numeric_cols)}")
    print(f"Variables categoricas: {len(categorical_cols)}")
    
    return df_scaled, numeric_cols, categorical_cols

def perform_pca_analysis(data, n_components=None):
    """
    Realiza analisis PCA completo
    """
    if n_components is None:
        n_components = min(data.shape[0], data.shape[1])
    
    pca = PCA(n_components=n_components)
    principal_components = pca.fit_transform(data)
    
    # Crear DataFrame con componentes
    pc_columns = [f'PC{i+1}' for i in range(n_components)]
    pc_df = pd.DataFrame(principal_components, columns=pc_columns)
    
    return pca, pc_df

def plot_variance_explained(pca, figsize=(12, 5)):
    """
    Grafica de varianza explicada estilo profesional
    """
    explained_variance = pca.explained_variance_ratio_
    cumulative_variance = np.cumsum(explained_variance)
    components = range(1, len(explained_variance) + 1)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
    
    # Scree plot
    bars = ax1.bar(components, explained_variance, alpha=0.7, color='steelblue')
    ax1.set_xlabel('Componentes Principales')
    ax1.set_ylabel('Proporcion de Varianza Explicada')
    ax1.set_title('A) Scree Plot - Varianza por Componente')
    ax1.grid(True, alpha=0.3)
    
    # Anotar valores en las barras
    for i, bar in enumerate(bars):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                f'{height:.3f}', ha='center', va='bottom', fontsize=9)
    
    # Varianza acumulada
    ax2.plot(components, cumulative_variance, 'o-', linewidth=2, markersize=6, 
             color='coral', label='Varianza Acumulada')
    ax2.axhline(y=0.8, color='red', linestyle='--', alpha=0.7, label='80% de varianza')
    ax2.axhline(y=0.9, color='orange', linestyle='--', alpha=0.7, label='90% de varianza')
    ax2.set_xlabel('Numero de Componentes')
    ax2.set_ylabel('Varianza Acumulada')
    ax2.set_title('B) Varianza Acumulada')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Anotar valores en puntos
    for i, (x, y) in enumerate(zip(components, cumulative_variance)):
        ax2.annotate(f'{y:.3f}', (x, y), textcoords="offset points", 
                    xytext=(0,10), ha='center', fontsize=9)
    
    plt.tight_layout()
    plt.show()
    
    # Informacion numerica
    print("\nINFORMACION DE VARIANZA EXPLICADA:")
    print("Componente | Varianza Individual | Varianza Acumulada")
    print("-" * 55)
    for i, (var, cum_var) in enumerate(zip(explained_variance, cumulative_variance)):
        print(f"PC{i+1:>2}      | {var:>18.3f} | {cum_var:>17.3f}")

def plot_pca_scores(pc_df, groups=None, figsize=(10, 8)):
    """
    Grafica de scores (proyeccion de muestras)
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    if groups is not None:
        unique_groups = groups.unique()
        colors = plt.cm.Set1(np.linspace(0, 1, len(unique_groups)))
        
        for i, group in enumerate(unique_groups):
            mask = groups == group
            ax.scatter(pc_df.loc[mask, 'PC1'], pc_df.loc[mask, 'PC2'],
                      c=[colors[i]], label=str(group), alpha=0.7, s=60, 
                      edgecolors='white', linewidth=0.5)
    else:
        ax.scatter(pc_df['PC1'], pc_df['PC2'], alpha=0.7, s=60, 
                  color='steelblue', edgecolors='white', linewidth=0.5)
    
    # Lineas de referencia
    ax.axhline(y=0, color='gray', linestyle='-', alpha=0.3)
    ax.axvline(x=0, color='gray', linestyle='-', alpha=0.3)
    
    # Porcentaje de varianza
    pca = None  # Esto se obtendra del contexto
    ax.set_xlabel(f'PC1')
    ax.set_ylabel(f'PC2')
    ax.set_title('PCA - Scores Plot (Proyeccion de Muestras)')
    
    if groups is not None:
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', title='Grupos')
    
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

def plot_correlation_circle(pca, feature_names, figsize=(10, 8)):
    """
    Circulo de correlaciones estilo DataCamp
    """
    loadings = pca.components_.T
    
    fig, ax = plt.subplots(figsize=figsize)
    
    # Circulo unitario
    circle = plt.Circle((0, 0), 1, fill=False, color='navy', linestyle='--', alpha=0.8, linewidth=1)
    ax.add_artist(circle)
    
    # Vectores de variables
    for i, feature in enumerate(feature_names):
        # Calcular angulo y distancia
        x, y = loadings[i, 0], loadings[i, 1]
        vector_length = np.sqrt(x**2 + y**2)
        
        # Solo mostrar variables con contribucion significativa
        if vector_length > 0.2:
            ax.arrow(0, 0, x, y, head_width=0.03, head_length=0.03, 
                    fc='red', ec='red', alpha=0.8, linewidth=1.5)
            
            # Posicionar etiqueta
            angle = np.arctan2(y, x)
            label_distance = 1.15
            
            ax.text(np.cos(angle) * label_distance, np.sin(angle) * label_distance,
                    feature, ha='center', va='center', fontsize=9, fontweight='bold',
                    bbox=dict(boxstyle="round,pad=0.2", facecolor="lightyellow", alpha=0.8))
    
    ax.set_xlim(-1.2, 1.2)
    ax.set_ylim(-1.2, 1.2)
    ax.set_xlabel('PC1')
    ax.set_ylabel('PC2')
    ax.set_title('Circulo de Correlaciones')
    ax.grid(True, alpha=0.3)
    ax.set_aspect('equal')
    
    # Anadir ejes de correlacion
    for i in np.arange(0.2, 1.2, 0.2):
        circle = plt.Circle((0, 0), i, fill=False, color='gray', linestyle=':', alpha=0.3)
        ax.add_artist(circle)
        ax.text(i, 0, f'{i}', ha='center', va='bottom', fontsize=8, alpha=0.7)
    
    plt.tight_layout()
    plt.show()

def plot_biplot(pc_df, pca, feature_names, groups=None, figsize=(12, 8)):
    """
    Biplot combinado: scores + loadings
    """
    loadings = pca.components_.T
    
    fig, ax = plt.subplots(figsize=figsize)
    
    # Plotear scores (puntos)
    if groups is not None:
        unique_groups = groups.unique()
        colors = plt.cm.Set1(np.linspace(0, 1, len(unique_groups)))
        
        for i, group in enumerate(unique_groups):
            mask = groups == group
            ax.scatter(pc_df.loc[mask, 'PC1'], pc_df.loc[mask, 'PC2'],
                      c=[colors[i]], label=str(group), alpha=0.6, s=50)
    else:
        ax.scatter(pc_df['PC1'], pc_df['PC2'], alpha=0.6, s=50, color='steelblue')
    
    # Plotear loadings (vectores)
    scaling_factor = 7
    
    for i, feature in enumerate(feature_names):
        x, y = loadings[i, 0], loadings[i, 1]
        vector_length = np.sqrt(x**2 + y**2)
        
        # Solo mostrar variables importantes
        if vector_length > 0.3:
            ax.arrow(0, 0, x * scaling_factor, y * scaling_factor,
                    head_width=0.2, head_length=0.2, 
                    fc='red', ec='red', alpha=0.8, linewidth=2)
            
            ax.text(x * scaling_factor * 1.1, y * scaling_factor * 1.1,
                    feature, color='red', fontsize=10, fontweight='bold',
                    ha='center', va='center',
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))
    
    # Lineas de referencia
    ax.axhline(y=0, color='gray', linestyle='-', alpha=0.3)
    ax.axvline(x=0, color='gray', linestyle='-', alpha=0.3)
    
    ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%} varianza)')
    ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%} varianza)')
    ax.set_title('Biplot - Scores y Loadings Combinados')
    
    if groups is not None:
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', title='Grupos')
    
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

def plot_variable_contributions(pca, feature_names, top_n=10, figsize=(10, 6)):
    """
    Grafica de contribuciones de variables a los componentes
    """
    contributions = np.abs(pca.components_)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
    
    # Contribuciones a PC1
    pc1_contrib = contributions[0]
    top_indices_pc1 = np.argsort(pc1_contrib)[-top_n:]
    
    y_pos = np.arange(len(top_indices_pc1))
    ax1.barh(y_pos, pc1_contrib[top_indices_pc1], color='skyblue')
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([feature_names[i] for i in top_indices_pc1])
    ax1.set_xlabel('Contribucion Absoluta')
    ax1.set_title(f'Top {top_n} Variables - PC1')
    
    # Contribuciones a PC2
    pc2_contrib = contributions[1]
    top_indices_pc2 = np.argsort(pc2_contrib)[-top_n:]
    
    y_pos = np.arange(len(top_indices_pc2))
    ax2.barh(y_pos, pc2_contrib[top_indices_pc2], color='lightcoral')
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([feature_names[i] for i in top_indices_pc2])
    ax2.set_xlabel('Contribucion Absoluta')
    ax2.set_title(f'Top {top_n} Variables - PC2')
    
    plt.tight_layout()
    plt.show()

def run_complete_pca_analysis(file_path, exclude_cols=None, color_by=None):
    """
    Ejecuta analisis PCA completo con visualizaciones profesionales
    """
    print("=" * 60)
    print("ANALISIS PCA PROFESIONAL")
    print("=" * 60)
    
    # Cargar y preparar datos
    df = load_and_preprocess_data(file_path)
    if df is None:
        return
    
    df_processed, numeric_cols, categorical_cols = prepare_data_for_pca(df, exclude_cols)
    
    # Seleccionar variable para colorear
    color_data = None
    if color_by and color_by in df.columns:
        color_data = df[color_by]
    elif categorical_cols:
        color_data = df[categorical_cols[0]]
    
    # Realizar PCA
    pca, pc_df = perform_pca_analysis(df_processed[numeric_cols], n_components=min(6, len(numeric_cols)))
    
    print(f"\nRESULTADOS PCA:")
    print(f"Componentes calculados: {pca.n_components_}")
    print(f"Varianza total explicada: {np.sum(pca.explained_variance_ratio_):.3f}")
    
    # Generar visualizaciones
    print("\nGENERANDO VISUALIZACIONES...")
    
    # 1. Varianza explicada
    plot_variance_explained(pca)
    
    # 2. Scores plot
    plot_pca_scores(pc_df, color_data)
    
    # 3. Circulo de correlaciones
    plot_correlation_circle(pca, numeric_cols)
    
    # 4. Biplot
    plot_biplot(pc_df, pca, numeric_cols, color_data)
    
    # 5. Contribuciones de variables
    plot_variable_contributions(pca, numeric_cols)
    
    print("\nANALISIS COMPLETADO")
    return pca, pc_df, df_processed

# Ejemplo de uso
if __name__ == "__main__":
    # Ejecutar analisis con el dataset real
    pca, pc_df, processed_data = run_complete_pca_analysis(
        file_path='data/chemometrics_example.xls',
        exclude_cols=['Unnamed: 0'],  # Excluir columna de identificacion
        color_by='concentration'  # Colorear por concentracion
    )