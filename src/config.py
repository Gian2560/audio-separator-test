import os

# --- HARDWARE CONFIG (NVIDIA A6000) ---
# Tienes 48GB VRAM.
# 128 es ideal, pero si te da error de memoria, baja a 64 o 32.
BATCH_SIZE = 8        
EPOCHS = 100
LEARNING_RATE = 1e-4

# --- AUDIO CONFIG ---
SAMPLE_RATE = 44100
N_FFT = 2048            # Ventana de análisis
HOP_LENGTH = 512        # Salto (Overlap)
NUM_CHANNELS = 2        # Estéreo

# AJUSTE CRÍTICO:
# Tus datos en disco tienen 431 frames, lo que equivale a 5.0 segundos exactos.
# Mantenemos 5.0 para que coincida con lo que ya procesaste.
DURATION = 5.0          

# --- DIMENSIONES DE ENTRADA (Cálculo Automático) ---
# Frecuencia: (2048 / 2) + 1 = 1025 bins (Correcto según tu chequeo)
FREQ_BINS = N_FFT // 2 + 1

# Tiempo: (44100 * 5.0) / 512 = 430.6 -> 431 frames (Correcto según tu chequeo)
TIME_FRAMES = int((SAMPLE_RATE * DURATION) // HOP_LENGTH) + 1

# Input Shape Final: (1025, 431, 2)
# Esto DEBE coincidir con lo que te salió en "check_shape.py"
INPUT_SHAPE = (FREQ_BINS, TIME_FRAMES, NUM_CHANNELS)

# --- RUTAS DE DIRECTORIOS ---
# Truco para obtener la raíz del proyecto (una carpeta arriba de src)
SRC_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(SRC_DIR)

# Rutas de datos
DATA_DIR = os.path.join(BASE_DIR, 'data')
RAW_DATA_DIR = os.path.join(DATA_DIR, 'raw', 'musdb18hq') 
PROCESSED_DATA_DIR = os.path.join(DATA_DIR, 'processed')

# Ruta para guardar los modelos (Vital para train.py)
CHECKPOINT_DIR = os.path.join(BASE_DIR, 'saved_models')

# Ruta para logs de TensorBoard
LOG_DIR = os.path.join(BASE_DIR, 'logs')

# --- PREVIEW DE CONFIGURACIÓN ---
def print_config():
    print(f"🔧 CONFIGURACIÓN:")
    print(f"   - Input Shape calculado: {INPUT_SHAPE}")
    print(f"   - Raw Data: {RAW_DATA_DIR}")
    print(f"   - Checkpoints: {CHECKPOINT_DIR}")

if __name__ == "__main__":
    print_config()