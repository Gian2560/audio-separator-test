# Audio Separator Core

Proyecto de separación de fuentes de audio (Music Source Separation) utilizando **DeepLabV3+ con backbone MobileNetV3**.
Diseñado para entrenamiento de alto rendimiento en GPU NVIDIA A6000 y optimizado para inferencia en tiempo real en dispositivos móviles (Android/TFLite).

## 📂 Estructura del Proyecto
- `src/`: Código fuente del modelo, data loaders y utilidades matemáticas.
- `scripts/`: Scripts ejecutables (entrenamiento, pre-procesamiento, inferencia).
- `notebooks/`: Experimentos exploratorios (Jupyter) y análisis de espectrogramas.
- `data/`: Datasets (Raw y Processed). *No incluido en el repo.*
- `saved_models/`: Checkpoints y pesos del modelo. *No incluido en el repo.*

## 🚀 Instalación y Configuración

Sigue estos pasos en orden estricto para configurar el entorno en un servidor Linux (Ubuntu/Debian) sin permisos de root.

### 1. Generar Estructura del Proyecto
Ejecuta este script inicial para crear las carpetas y generar los archivos de configuración base.

```bash
python setup_project.py
```

### 2. Configuración de FFmpeg (Local)
Este proyecto requiere FFmpeg. Como no tenemos permisos de administrador (sudo), usaremos un script para descargar una versión portable en la carpeta `bin/`.

```bash
# 1. Dar permisos de ejecución al script
chmod +x scripts/install_ffmpeg.sh

# 2. Ejecutar el instalador
./scripts/install_ffmpeg.sh
```

### 3. Crear y Configurar Entorno Virtual
Utilizaremos `venv` con el nombre `audio_project` y lo configuraremos para que detecte automáticamente nuestro FFmpeg local.

```bash
# 1. Crear el entorno llamado 'audio_project'
python -m venv audio_project

# 2. [IMPORTANTE] Vincular FFmpeg al entorno
# Inyectamos la ruta de 'bin' en el script de activación de TU entorno
echo 'export PATH="$VIRTUAL_ENV/../bin:$PATH"' >> audio_project/bin/activate

# 3. Activar el entorno
source audio_project/bin/activate

# 4. Verificación (Debe mostrar la versión instalada en ./bin)
ffmpeg -version
```

### 4. Instalar Dependencias de Python
Una vez activo el entorno (verás `(venv)` en la terminal), instala las librerías:

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 5. Descarga del Dataset (MUSDB18-HQ)
Descarga directa del dataset de alta calidad (25GB) desde Zenodo. Este proceso puede tardar dependiendo de tu conexión.

```bash
# 1. Descargar el zip
wget https://zenodo.org/record/3338373/files/musdb18hq.zip?download=1 -O data/raw/musdb18hq.zip

# 2. Descomprimir
unzip data/raw/musdb18hq.zip -d data/raw/musdb18hq

# 3. Limpiar el zip para ahorrar espacio
rm data/raw/musdb18hq.zip
```

### 6. Pre-procesamiento de Datos
Antes de entrenar, convertimos el audio a espectrogramas (`.npy`) para optimizar la velocidad.

**Importante:** Asegúrate de que en `src/config.py` la variable `RAW_DATA_DIR` apunte a la carpeta correcta:

```python
# src/config.py
RAW_DATA_DIR = os.path.join(DATA_DIR, 'raw', 'musdb18hq')
```

Ejecuta el script de conversión:

```bash
python scripts/preprocess_data.py
```

Deberías ver una barra de progreso procesando las canciones.
python scripts/preprocess_data.py