from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
import pandas as pd
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import wordnet

# Configurar la ruta donde nltk buscará los datos descargados
nltk.data.path.append(r'C:\Users\ruben\AppData\Roaming\nltk_data')

# Descargar los paquetes necesarios de NLTK si no están ya descargados
nltk.download('punkt_tab', quiet=True)
nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('omw-1.4', quiet=True)

# ==========================================
# ETAPA 4: Carga del dataset
# ==========================================

def cargar_dataset(ruta_csv='DataSet/netflix_titles.csv'):
    """
    Carga el dataset de Netflix desde un archivo CSV.
    Solo mantiene las columnas: show_id, type, title, release_year, listed_in y description.
    
    Args:
        ruta_csv (str): Ruta al archivo CSV del dataset
        
    Returns:
        pandas.DataFrame: DataFrame con los datos de Netflix (solo columnas seleccionadas)
    """
    try:
        # Columnas que se usarán en el proyecto
        columnas_necesarias = ['show_id', 'type', 'title', 'release_year', 'listed_in', 'description']
        
        df = pd.read_csv(ruta_csv)
        
        # Verificar que todas las columnas necesarias existan
        columnas_faltantes = [col for col in columnas_necesarias if col not in df.columns]
        if columnas_faltantes:
            raise ValueError(f"Columnas faltantes en el dataset: {', '.join(columnas_faltantes)}")
        
        # Filtrar solo las columnas necesarias
        df_filtrado = df[columnas_necesarias].copy()
        
        print(f"✓ Dataset cargado exitosamente. Filas: {len(df_filtrado)}, Columnas usadas: {len(df_filtrado.columns)}")
        print(f"✓ Columnas seleccionadas: {', '.join(columnas_necesarias)}")
        
        return df_filtrado
    except FileNotFoundError:
        raise FileNotFoundError(f"No se encontró el archivo: {ruta_csv}")
    except Exception as e:
        raise Exception(f"Error al cargar el dataset: {str(e)}")

def explorar_dataset(df):
    """
    Explora el dataset y muestra información sobre sus columnas y estructura.
    
    Args:
        df (pandas.DataFrame): DataFrame a explorar
        
    Returns:
        dict: Diccionario con información del dataset
    """
    info = {
        'total_filas': len(df),
        'total_columnas': len(df.columns),
        'nombres_columnas': df.columns.tolist(),
        'tipos_datos': df.dtypes.to_dict(),
        'valores_nulos': df.isnull().sum().to_dict(),
        'muestra_datos': df.head(3).to_dict('records')
    }
    return info

# Cargar el dataset al iniciar
print("\n" + "="*50)
print("Cargando dataset de Netflix...")
print("="*50)
dataset = cargar_dataset()
info_dataset = explorar_dataset(dataset)

# Mostrar información del dataset
print("\n" + "="*50)
print("INFORMACIÓN DEL DATASET")
print("="*50)
print(f"Total de filas: {info_dataset['total_filas']}")
print(f"Total de columnas: {info_dataset['total_columnas']}")
print(f"\nColumnas identificadas: {', '.join(info_dataset['nombres_columnas'])}")
print("\n" + "="*50)

# ==========================================
# ETAPA 5: Inicialización de la API
# ==========================================

# Crear la instancia de FastAPI
app = FastAPI(
    title="Mi aplicación de películas",
    version="1.0.0"
)

# ==========================================
# Funciones auxiliares para procesamiento de texto
# ==========================================

def tokenizar_texto(texto):
    """
    Tokeniza y normaliza un texto usando NLTK.
    
    Args:
        texto (str): Texto a tokenizar
        
    Returns:
        list: Lista de tokens normalizados
    """
    if pd.isna(texto):
        return []
    
    # Tokenizar el texto
    tokens = word_tokenize(str(texto).lower())
    return tokens

def calcular_similitud(descripcion_usuario, descripcion_pelicula):
    """
    Calcula la similitud entre dos descripciones basándose en palabras comunes.
    
    Args:
        descripcion_usuario (str): Descripción ingresada por el usuario
        descripcion_pelicula (str): Descripción de la película
        
    Returns:
        float: Puntuación de similitud (0-1)
    """
    tokens_usuario = set(tokenizar_texto(descripcion_usuario))
    tokens_pelicula = set(tokenizar_texto(descripcion_pelicula))
    
    if not tokens_usuario or not tokens_pelicula:
        return 0.0
    
    # Calcular palabras en común
    palabras_comunes = tokens_usuario.intersection(tokens_pelicula)
    
    # Calcular similitud (Jaccard similarity)
    total_palabras = tokens_usuario.union(tokens_pelicula)
    similitud = len(palabras_comunes) / len(total_palabras) if total_palabras else 0.0
    
    return similitud

# ==========================================
# ETAPA 6: Rutas de la API
# ==========================================

@app.get("/", response_class=HTMLResponse)
async def ruta_inicial():
    """
    Ruta inicial - Mensaje de bienvenida
    """
    mensaje = """
    <html>
        <head>
            <title>Mi Aplicación de Películas</title>
            <style>
                body { font-family: Arial, sans-serif; padding: 40px; background-color: #f4f4f4; }
                .container { max-width: 800px; margin: 0 auto; background: white; padding: 30px; border-radius: 10px; box-shadow: 0 0 10px rgba(0,0,0,0.1); }
                h1 { color: #e50914; }
                ul { line-height: 1.8; }
                a { color: #e50914; text-decoration: none; }
                a:hover { text-decoration: underline; }
            </style>
        </head>
        <body>
            <div class="container">
                <h1>🎬 ¡Bienvenido a Mi Aplicación de Películas! 🎬</h1>
                <p>Esta es una API desarrollada con FastAPI para explorar el catálogo de películas de Netflix.</p>
                <h3>Rutas disponibles:</h3>
                <ul>
                    <li><a href="/peliculas">📋 /peliculas</a> - Obtener lista completa de películas</li>
                    <li><a href="/docs">📚 /docs</a> - Documentación interactiva de la API</li>
                    <li><a href="/pelicula/{show_id}">🔍 /pelicula/&lt;ID&gt;</a> - Buscar película por ID específico</li>
                    <li><a href="/peliculas/categoria/Dramas">🎭 /peliculas/categoria/&lt;categoria&gt;</a> - Filtrar por categoría</li>
                    <li><a href="/peliculas/buscar?descripcion=acción">🤖 /peliculas/buscar?descripcion=&lt;texto&gt;</a> - API: Buscar por descripción</li>
                </ul>
                <h3 style="margin-top: 30px; border-top: 2px solid #e50914; padding-top: 20px;">🎮 Interfaz Visual:</h3>
                <ul>
                    <li><a href="/chatbot" style="font-size: 1.2em; font-weight: bold;">💬 Chatbot Interactivo</a> - Interfaz visual para búsqueda de películas</li>
                </ul>
                <p><strong>Versión:</strong> 1.0.0</p>
            </div>
        </body>
    </html>
    """
    return mensaje

@app.get("/peliculas")
async def obtener_lista_peliculas():
    """
    Obtener la lista completa de todas las películas disponibles en el dataset.
    """
    try:
        peliculas = dataset.to_dict('records')
        return {
            "total": len(peliculas),
            "peliculas": peliculas
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error al obtener la lista de películas: {str(e)}")

@app.get("/pelicula/{show_id}")
async def obtener_pelicula_por_id(show_id: str):
    """
    Obtener una película específica según su ID.
    
    Args:
        show_id (str): ID de la película a buscar
    """
    try:
        pelicula = dataset[dataset['show_id'] == show_id]
        
        if pelicula.empty:
            raise HTTPException(status_code=404, detail=f"No se encontró ninguna película con el ID: {show_id}")
        
        return pelicula.to_dict('records')[0]
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error al buscar la película: {str(e)}")

@app.get("/peliculas/categoria/{categoria}")
async def obtener_peliculas_por_categoria(categoria: str):
    """
    Obtener lista de películas filtradas según la categoría solicitada.
    
    Args:
        categoria (str): Categoría a filtrar (ej: "Dramas", "Comedies", "Action & Adventure")
    """
    try:
        # Buscar películas que contengan la categoría en la columna 'listed_in'
        peliculas_filtradas = dataset[dataset['listed_in'].str.contains(categoria, case=False, na=False)]
        
        if peliculas_filtradas.empty:
            raise HTTPException(
                status_code=404, 
                detail=f"No se encontraron películas en la categoría: {categoria}"
            )
        
        return {
            "categoria_buscada": categoria,
            "total_encontradas": len(peliculas_filtradas),
            "peliculas": peliculas_filtradas.to_dict('records')
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error al filtrar por categoría: {str(e)}")

# ==========================================
# ETAPA 7: Ruta del Chatbot
# ==========================================

@app.get("/peliculas/buscar")
async def buscar_peliculas_por_descripcion(descripcion: str):
    """
    Buscar películas que concuerden con la descripción proporcionada por el usuario.
    Utiliza procesamiento de texto con NLTK para calcular similitud entre descripciones.
    
    Args:
        descripcion (str): Descripción de la película que busca el usuario
        
    Returns:
        dict: Diccionario con las películas encontradas ordenadas por similitud
    """
    try:
        if not descripcion or len(descripcion.strip()) == 0:
            raise HTTPException(status_code=400, detail="La descripción no puede estar vacía")
        
        # Filtrar películas con descripción válida
        dataset_con_descripcion = dataset[dataset['description'].notna()].copy()
        
        if dataset_con_descripcion.empty:
            raise HTTPException(status_code=404, detail="No hay películas con descripción disponible")
        
        # Calcular similitud para cada película
        resultados = []
        for idx, row in dataset_con_descripcion.iterrows():
            similitud = calcular_similitud(descripcion, row['description'])
            if similitud > 0:  # Solo incluir si hay alguna similitud
                resultado = row.to_dict()
                resultado['similitud'] = round(similitud, 4)
                resultados.append(resultado)
        
        # Ordenar por similitud (mayor a menor)
        resultados_ordenados = sorted(resultados, key=lambda x: x['similitud'], reverse=True)
        
        if not resultados_ordenados:
            raise HTTPException(
                status_code=404, 
                detail=f"No se encontraron películas similares a: {descripcion}"
            )
        
        return {
            "descripcion_buscada": descripcion,
            "total_encontradas": len(resultados_ordenados),
            "peliculas": resultados_ordenados[:10]  # Top 10 resultados más similares
        }
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error al buscar por descripción: {str(e)}")

# ==========================================
# ETAPA 8: Interfaz Visual del Chatbot
# ==========================================

@app.get("/chatbot", response_class=HTMLResponse)
async def interfaz_chatbot():
    """
    Interfaz visual interactiva para el chatbot de búsqueda de películas.
    """
    html = """
    <!DOCTYPE html>
    <html lang="es">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>Chatbot de Películas - Mi Aplicación</title>
        <style>
            * {
                margin: 0;
                padding: 0;
                box-sizing: border-box;
            }
            
            body {
                font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                min-height: 100vh;
                display: flex;
                justify-content: center;
                align-items: center;
                padding: 20px;
            }
            
            .container {
                background: white;
                border-radius: 20px;
                box-shadow: 0 20px 60px rgba(0, 0, 0, 0.3);
                width: 100%;
                max-width: 900px;
                overflow: hidden;
            }
            
            .header {
                background: linear-gradient(135deg, #e50914 0%, #b1060f 100%);
                color: white;
                padding: 30px;
                text-align: center;
            }
            
            .header h1 {
                font-size: 2em;
                margin-bottom: 10px;
            }
            
            .header p {
                opacity: 0.9;
            }
            
            .chat-container {
                height: 500px;
                overflow-y: auto;
                padding: 20px;
                background: #f8f9fa;
            }
            
            .message {
                margin-bottom: 15px;
                animation: slideIn 0.3s ease;
            }
            
            @keyframes slideIn {
                from {
                    opacity: 0;
                    transform: translateY(10px);
                }
                to {
                    opacity: 1;
                    transform: translateY(0);
                }
            }
            
            .user-message {
                text-align: right;
            }
            
            .user-message .message-bubble {
                background: #007bff;
                color: white;
                display: inline-block;
                padding: 12px 18px;
                border-radius: 20px 20px 5px 20px;
                max-width: 70%;
                text-align: left;
            }
            
            .bot-message .message-bubble {
                background: white;
                color: #333;
                display: inline-block;
                padding: 12px 18px;
                border-radius: 20px 20px 20px 5px;
                max-width: 70%;
                box-shadow: 0 2px 5px rgba(0, 0, 0, 0.1);
            }
            
            .pelicula-resultado {
                background: white;
                border-left: 4px solid #e50914;
                padding: 15px;
                margin: 10px 0;
                border-radius: 8px;
                box-shadow: 0 2px 8px rgba(0, 0, 0, 0.1);
                animation: fadeIn 0.5s ease;
            }
            
            @keyframes fadeIn {
                from { opacity: 0; transform: translateX(-10px); }
                to { opacity: 1; transform: translateX(0); }
            }
            
            .pelicula-resultado h4 {
                color: #e50914;
                margin-bottom: 8px;
                font-size: 1.2em;
            }
            
            .pelicula-info {
                display: flex;
                flex-wrap: wrap;
                gap: 15px;
                margin: 10px 0;
                font-size: 0.9em;
                color: #666;
            }
            
            .pelicula-info span {
                background: #f0f0f0;
                padding: 5px 12px;
                border-radius: 15px;
            }
            
            .pelicula-descripcion {
                margin-top: 10px;
                color: #555;
                line-height: 1.5;
                font-size: 0.95em;
            }
            
            .similitud-badge {
                background: #28a745;
                color: white;
                padding: 4px 10px;
                border-radius: 12px;
                font-size: 0.8em;
                float: right;
            }
            
            .input-container {
                padding: 20px;
                background: white;
                border-top: 1px solid #e0e0e0;
                display: flex;
                gap: 10px;
            }
            
            #mensajeInput {
                flex: 1;
                padding: 15px;
                border: 2px solid #e0e0e0;
                border-radius: 25px;
                font-size: 1em;
                outline: none;
                transition: border-color 0.3s;
            }
            
            #mensajeInput:focus {
                border-color: #e50914;
            }
            
            #enviarBtn {
                padding: 15px 30px;
                background: linear-gradient(135deg, #e50914 0%, #b1060f 100%);
                color: white;
                border: none;
                border-radius: 25px;
                font-size: 1em;
                cursor: pointer;
                transition: transform 0.2s;
                font-weight: bold;
            }
            
            #enviarBtn:hover {
                transform: scale(1.05);
            }
            
            #enviarBtn:disabled {
                opacity: 0.5;
                cursor: not-allowed;
            }
            
            .loading {
                text-align: center;
                padding: 20px;
                color: #666;
            }
            
            .loading::after {
                content: "...";
                animation: dots 1.5s infinite;
            }
            
            @keyframes dots {
                0%, 20% { content: "."; }
                40% { content: ".."; }
                60%, 100% { content: "..."; }
            }
            
            .emoji {
                font-size: 1.2em;
            }
        </style>
    </head>
    <body>
        <div class="container">
            <div class="header">
                <h1>🎬 Chatbot de Películas</h1>
                <p>Describe el tipo de película que buscas y te recomendaremos las mejores opciones</p>
            </div>
            
            <div class="chat-container" id="chatContainer">
                <div class="message bot-message">
                    <div class="message-bubble">
                        👋 ¡Hola! Soy tu asistente de películas. Describe el tipo de película que te gustaría ver y te mostraré recomendaciones basadas en tu descripción.
                        <br><br>
                        <strong>Ejemplo:</strong> "Quiero ver una película de acción con aventuras"
                    </div>
                </div>
            </div>
            
            <div class="input-container">
                <input type="text" 
                       id="mensajeInput" 
                       placeholder="Ej: Quiero ver una película de terror con zombies..."
                       onkeypress="if(event.key === 'Enter') enviarMensaje()">
                <button id="enviarBtn" onclick="enviarMensaje()">Enviar 🚀</button>
            </div>
        </div>
        
        <script>
            async function enviarMensaje() {
                const input = document.getElementById('mensajeInput');
                const button = document.getElementById('enviarBtn');
                const descripcion = input.value.trim();
                
                if (!descripcion) {
                    alert('Por favor, ingresa una descripción');
                    return;
                }
                
                // Deshabilitar botón y input
                button.disabled = true;
                input.disabled = true;
                button.textContent = 'Buscando...';
                
                // Agregar mensaje del usuario al chat
                agregarMensajeUsuario(descripcion);
                
                // Limpiar input
                input.value = '';
                
                // Hacer petición al API
                try {
                    const response = await fetch(`/peliculas/buscar?descripcion=${encodeURIComponent(descripcion)}`);
                    
                    if (response.ok) {
                        const data = await response.json();
                        mostrarResultados(data);
                    } else {
                        const errorData = await response.json();
                        agregarMensajeBot("❌ " + errorData.detail);
                    }
                } catch (error) {
                    agregarMensajeBot("❌ Error al buscar películas. Por favor, intenta nuevamente.");
                    console.error('Error:', error);
                } finally {
                    // Rehabilitar botón y input
                    button.disabled = false;
                    input.disabled = false;
                    button.textContent = 'Enviar 🚀';
                }
            }
            
            function agregarMensajeUsuario(mensaje) {
                const chatContainer = document.getElementById('chatContainer');
                const div = document.createElement('div');
                div.className = 'message user-message';
                div.innerHTML = `<div class="message-bubble">${mensaje}</div>`;
                chatContainer.appendChild(div);
                chatContainer.scrollTop = chatContainer.scrollHeight;
            }
            
            function agregarMensajeBot(mensaje) {
                const chatContainer = document.getElementById('chatContainer');
                const div = document.createElement('div');
                div.className = 'message bot-message';
                div.innerHTML = `<div class="message-bubble">${mensaje}</div>`;
                chatContainer.appendChild(div);
                chatContainer.scrollTop = chatContainer.scrollHeight;
            }
            
            function mostrarResultados(data) {
                const chatContainer = document.getElementById('chatContainer');
                
                const div = document.createElement('div');
                div.className = 'message bot-message';
                
                let html = `<div class="message-bubble">
                    🎯 Encontré <strong>${data.total_encontradas}</strong> película(s) relacionada(s) con "${data.descripcion_buscada}":
                    <br><br>
                `;
                
                data.peliculas.forEach(pelicula => {
                    const similitud = (pelicula.similitud * 100).toFixed(1);
                    html += `
                        <div class="pelicula-resultado">
                            <span class="similitud-badge">${similitud}% similar</span>
                            <h4>${pelicula.title}</h4>
                            <div class="pelicula-info">
                                <span>${pelicula.type}</span>
                                <span>📅 ${pelicula.release_year}</span>
                                <span>🏷️ ${pelicula.listed_in}</span>
                            </div>
                            <div class="pelicula-descripcion">${pelicula.description}</div>
                        </div>
                    `;
                });
                
                html += '</div>';
                div.innerHTML = html;
                chatContainer.appendChild(div);
                chatContainer.scrollTop = chatContainer.scrollHeight;
            }
        </script>
    </body>
    </html>
    """
    return html

