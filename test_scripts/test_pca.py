import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# Función de data loading
def load_data(file_path):
    """
    Carga datos desde archivo CSV o Excel
    """
    try:
        if file_path.endswith('.csv'):
            df = pd.read_csv(file_path)
        elif file_path.endswith('.xlsx'):
            df = pd.read_excel(file_path, engine='openpyxl')
        elif file_path.endswith('.xls'):
            try:
                df = pd.read_excel(file_path, engine='xlrd')
            except ImportError:
                print("Error: Necesitas instalar xlrd para archivos .xls")
                return None
        else:
            print("Formato de archivo no soportado. Use CSV o Excel.")
            return None
        
        print(f"Datos cargados: {df.shape[0]} filas, {df.shape[1]} columnas")
        return df
    except Exception as e:
        print(f"Error cargando archivo: {e}")
        return None

def handle_missing_values(df, method='eliminar'):
    """
    Maneja valores faltantes
    """
    df_clean = df.copy()
    
    if method == 'eliminar':
        df_clean = df_clean.dropna()
        print(f"Eliminadas {len(df) - len(df_clean)} filas con valores faltantes")
    elif method == 'media':
        numeric_cols = df_clean.select_dtypes(include=[np.number]).columns
        df_clean[numeric_cols] = df_clean[numeric_cols].fillna(df_clean[numeric_cols].mean())
        print("Valores faltantes imputados con la media")
    
    return df_clean

def standardize_data(df, columns=None, method='estandarizar'):
    """
    Estandariza o normaliza los datos
    """
    from sklearn.preprocessing import StandardScaler, MinMaxScaler
    
    df_scaled = df.copy()
    
    if columns is None:
        columns = df.select_dtypes(include=[np.number]).columns
    
    if method == 'estandarizar':
        scaler = StandardScaler()
        df_scaled[columns] = scaler.fit_transform(df_scaled[columns])
        print("Datos estandarizados")
    elif method == 'normalizar':
        scaler = MinMaxScaler()
        df_scaled[columns] = scaler.fit_transform(df_scaled[columns])
        print("Datos normalizados")
    
    return df_scaled, scaler

# Funciones PCA profesionales corregidas
def perform_pca(data, n_components=None, scale_data=True):
    """
    Realiza análisis de componentes principales
    """
    if scale_data:
        scaler = StandardScaler()
        data_scaled = scaler.fit_transform(data)
    else:
        data_scaled = data
        scaler = None
    
    if n_components is None:
        n_components = min(data.shape[0], data.shape[1])
    
    pca = PCA(n_components=n_components)
    principal_components = pca.fit_transform(data_scaled)
    
    pc_columns = [f'PC{i+1}' for i in range(n_components)]
    pc_df = pd.DataFrame(principal_components, columns=pc_columns)
    
    return pca, pc_df, scaler

def plot_scree_plot(pca):
    """
    Scree plot profesional para PCA
    """
    explained_variance = pca.explained_variance_ratio_
    components = range(1, len(explained_variance) + 1)
    
    fig = go.Figure()
    
    fig.add_trace(go.Bar(
        x=[f'PC{i}' for i in components],
        y=explained_variance,
        name='Varianza Individual',
        marker_color='#2E86AB',
        opacity=0.8
    ))
    
    cumulative_variance = np.cumsum(explained_variance)
    fig.add_trace(go.Scatter(
        x=[f'PC{i}' for i in components],
        y=cumulative_variance,
        name='Varianza Acumulada',
        mode='lines+markers',
        line=dict(color='#A23B72', width=3),
        marker=dict(size=8, color='#A23B72')
    ))
    
    fig.update_layout(
        title={
            'text': 'Scree Plot - Análisis de Componentes Principales',
            'x': 0.5,
            'xanchor': 'center',
            'font': {'size': 16, 'color': '#333333'}
        },
        xaxis_title='Componentes Principales',
        yaxis_title='Proporción de Varianza Explicada',
        showlegend=True,
        template='plotly_white',
        height=500,
        font=dict(family="Arial, sans-serif", size=12, color="#333333"),
        plot_bgcolor='white',
        paper_bgcolor='white'
    )
    
    fig.add_hline(y=0.8, line_dash="dash", line_color="#F18F01", 
                  annotation_text="80% de varianza")
    
    return fig

def plot_pca_scores(pc_df, color_by=None, title="Scores Plot - PCA"):
    """
    Gráfica de scores profesional
    """
    if len(pc_df.columns) >= 2:
        # Paleta de colores profesional
        color_scale = px.colors.sequential.Viridis
        
        fig = px.scatter(
            pc_df, x='PC1', y='PC2',
            color=color_by,
            title=title,
            opacity=0.8,
            template='plotly_white',
            color_continuous_scale=color_scale if color_by and pd.api.types.is_numeric_dtype(color_by) else None
        )
        
        fig.add_hline(y=0, line_width=1, line_dash="dash", line_color="gray")
        fig.add_vline(x=0, line_width=1, line_dash="dash", line_color="gray")
        
        fig.update_layout(
            font=dict(family="Arial, sans-serif", size=12, color="#333333"),
            plot_bgcolor='white',
            paper_bgcolor='white'
        )
        
        fig.update_traces(
            marker=dict(size=8, line=dict(width=1, color='DarkSlateGrey'))
        )
        
        return fig
    return None

def plot_pca_loadings(pca, feature_names, top_features=10):
    """
    Gráfica de loadings corregida - SIN textposition
    """
    loadings = pca.components_.T
    loadings_df = pd.DataFrame(loadings[:, :2], 
                              index=feature_names, 
                              columns=['PC1', 'PC2'])
    
    loadings_df['importance'] = np.sqrt(loadings_df['PC1']**2 + loadings_df['PC2']**2)
    top_loadings = loadings_df.nlargest(top_features, 'importance')
    
    fig = go.Figure()
    
    # Añadir vectores de loadings CORREGIDO
    for feature in top_loadings.index:
        fig.add_annotation(
            ax=0, ay=0,
            axref='x', ayref='y',
            x=top_loadings.loc[feature, 'PC1'],
            y=top_loadings.loc[feature, 'PC2'],
            showarrow=True,
            arrowsize=1.5,
            arrowhead=2,
            arrowcolor='#A23B72',
            arrowwidth=2,
            text=feature,
            font=dict(size=10, color='#333333'),
            bgcolor='rgba(255,255,255,0.8)',
            bordercolor='#333333',
            borderwidth=1
        )
    
    # Círculo de correlación
    theta = np.linspace(0, 2*np.pi, 100)
    fig.add_trace(go.Scatter(
        x=np.cos(theta), y=np.sin(theta),
        mode='lines',
        line=dict(color='gray', dash='dash', width=1),
        name='Correlación = 1'
    ))
    
    fig.update_layout(
        title={
            'text': f'Loadings Plot - Top {top_features} Variables',
            'x': 0.5,
            'xanchor': 'center',
            'font': {'size': 16, 'color': '#333333'}
        },
        xaxis_title='PC1',
        yaxis_title='PC2',
        template='plotly_white',
        showlegend=False,
        xaxis=dict(range=[-1.1, 1.1]),
        yaxis=dict(range=[-1.1, 1.1]),
        font=dict(family="Arial, sans-serif", size=12, color="#333333"),
        plot_bgcolor='white',
        paper_bgcolor='white'
    )
    
    return fig

def plot_biplot(pc_df, pca, feature_names, color_by=None, top_features=8):
    """
    Biplot profesional corregido
    """
    fig = plot_pca_scores(pc_df, color_by, "Biplot - PCA")
    
    if fig is None:
        return None
    
    loadings = pca.components_.T
    scaling_factor = 0.25
    
    importance = np.sqrt(loadings[:, 0]**2 + loadings[:, 1]**2)
    top_indices = np.argsort(importance)[-top_features:]
    
    for i in top_indices:
        fig.add_annotation(
            ax=0, ay=0,
            axref='x', ayref='y',
            x=loadings[i, 0] * scaling_factor * max(abs(pc_df['PC1'])),
            y=loadings[i, 1] * scaling_factor * max(abs(pc_df['PC2'])),
            showarrow=True,
            arrowsize=1.5,
            arrowhead=2,
            arrowcolor='#A23B72',
            arrowwidth=2,
            text=feature_names[i],
            font=dict(size=10, color='#A23B72'),
            bgcolor='rgba(255,255,255,0.9)',
            bordercolor='#A23B72'
        )
    
    fig.update_layout(title="Biplot - Scores y Loadings")
    return fig

def plot_pca_3d(pc_df, color_by=None):
    """
    Gráfica 3D profesional
    """
    if len(pc_df.columns) >= 3:
        fig = px.scatter_3d(
            pc_df, x='PC1', y='PC2', z='PC3',
            color=color_by,
            title='PCA 3D - Space Plot',
            opacity=0.8,
            template='plotly_white',
            color_continuous_scale=px.colors.sequential.Viridis
        )
        
        fig.update_layout(
            font=dict(family="Arial, sans-serif", size=12, color="#333333")
        )
        
        return fig
    return None

def plot_variance_heatmap(pca, feature_names):
    """
    Heatmap profesional de contribuciones
    """
    loadings = pca.components_
    
    fig = px.imshow(
        loadings,
        x=[f'PC{i+1}' for i in range(loadings.shape[0])],
        y=feature_names,
        title='Heatmap de Loadings - Contribuciones por Variable',
        color_continuous_scale='RdBu_r',
        aspect="auto"
    )
    
    fig.update_layout(
        xaxis_title="Componentes Principales",
        yaxis_title="Variables",
        template='plotly_white',
        font=dict(family="Arial, sans-serif", size=12, color="#333333"),
        height=500
    )
    
    return fig

def run_pca_with_real_data():
    """
    Ejecuta PCA con la base de datos real - CORREGIDO
    """
    print("INICIANDO ANÁLISIS PCA CON BASE DE DATOS REAL...")
    
    # Cargar datos
    df = load_data('data/chemometrics_example.xls')
    
    if df is None:
        print("No se pudo cargar el archivo. Creando datos de prueba...")
        np.random.seed(42)
        df = pd.DataFrame({
            'C12A': np.random.normal(100, 20, 50),
            'C13A': np.random.normal(50, 15, 50),
            'C14A': np.random.normal(200, 30, 50),
            'C15A': np.random.normal(75, 10, 50),
            'C16A': np.random.normal(150, 25, 50),
            'feedstock': np.random.choice([1, 2, 3, 4], 50),
            'concentration': np.random.choice([1, 2, 3, 4, 5, 6], 50)
        })
    
    print(f"\nINFORMACIÓN DEL DATASET:")
    print(f"Forma: {df.shape}")
    print(f"Columnas: {list(df.columns)}")
    
    # Preprocesamiento
    print("\nPREPROCESAMIENTO DE DATOS...")
    df_clean = handle_missing_values(df, method='media')
    
    # Excluir columnas no numéricas para PCA
    exclude_cols = ['Unnamed: 0']  # Excluir columna de texto
    numeric_cols = [col for col in df_clean.select_dtypes(include=[np.number]).columns 
                   if col not in exclude_cols]
    
    df_scaled, scaler = standardize_data(df_clean, columns=numeric_cols, method='estandarizar')
    
    # Variable para colorear - usar concentration o feedstock
    color_column = None
    if 'concentration' in df_clean.columns:
        color_column = df_clean['concentration']
    elif 'feedstock' in df_clean.columns:
        color_column = df_clean['feedstock']
    
    print(f"Variables numéricas para PCA: {numeric_cols}")
    print(f"Variable para colorear: {color_column.name if color_column is not None else 'None'}")
    
    # Realizar PCA
    print("\nREALIZANDO ANÁLISIS PCA...")
    pca, pc_df, pca_scaler = perform_pca(df_scaled[numeric_cols], n_components=min(5, len(numeric_cols)))
    
    print(f"RESULTADOS PCA:")
    print(f"Componentes calculados: {pca.n_components_}")
    print(f"Varianza explicada: {pca.explained_variance_ratio_}")
    print(f"Varianza acumulada: {np.cumsum(pca.explained_variance_ratio_)}")
    
    # GENERAR VISUALIZACIONES CORREGIDAS
    print("\nGENERANDO VISUALIZACIONES PROFESIONALES...")
    
    try:
        # 1. Scree Plot
        print("1. Generando Scree Plot...")
        fig1 = plot_scree_plot(pca)
        fig1.show()
        
        # 2. Scores Plot
        print("2. Generando Scores Plot...")
        fig2 = plot_pca_scores(pc_df, color_by=color_column)
        if fig2:
            fig2.show()
        
        # 3. Loadings Plot CORREGIDO
        print("3. Generando Loadings Plot...")
        fig3 = plot_pca_loadings(pca, numeric_cols, top_features=min(8, len(numeric_cols)))
        if fig3:
            fig3.show()
        
        # 4. Biplot
        print("4. Generando Biplot...")
        fig4 = plot_biplot(pc_df, pca, numeric_cols, color_by=color_column)
        if fig4:
            fig4.show()
        
        # 5. 3D Plot
        if len(pc_df.columns) >= 3:
            print("5. Generando gráfica 3D...")
            fig5 = plot_pca_3d(pc_df, color_by=color_column)
            if fig5:
                fig5.show()
        
        # 6. Heatmap
        print("6. Generando Heatmap...")
        fig6 = plot_variance_heatmap(pca, numeric_cols)
        fig6.show()
        
    except Exception as e:
        print(f"Error generando gráficas: {e}")
        return pca, pc_df, df_clean
    
    print("\nANÁLISIS COMPLETADO EXITOSAMENTE")
    
    # Información interpretativa
    print(f"\nINTERPRETACIÓN:")
    print(f"- PC1 explica {pca.explained_variance_ratio_[0]:.1%} de la varianza total")
    print(f"- PC2 explica {pca.explained_variance_ratio_[1]:.1%} de la varianza total")
    print(f"- Las 2 primeras componentes explican {np.sum(pca.explained_variance_ratio_[:2]):.1%} de la varianza")
    
    return pca, pc_df, df_clean

# Ejecutar el análisis completo
if __name__ == "__main__":
    pca, pc_df, original_data = run_pca_with_real_data()