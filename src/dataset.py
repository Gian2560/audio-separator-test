# Código para tf.data.Dataset y DataGenerators

import os
import glob
import numpy as np
import tensorflow as tf
from src.config import *

def load_numpy_file(x_path, y_path):
    """
    Función auxiliar para cargar los archivos .npy desde el disco.
    TensorFlow no sabe leer numpy nativamente, así que usamos este wrapper.
    """
    # x_path e y_path vienen como bytes (Tensores de cadena), hay que decodificarlos
    x = np.load(x_path.numpy().decode('utf-8'))
    y = np.load(y_path.numpy().decode('utf-8'))
    
    # Asegurar tipos de datos (float32 es lo que pide la GPU)
    return x.astype(np.float32), y.astype(np.float32)

def tf_load_wrapper(x_path, y_path):
    """
    Envuelve la función numpy dentro de una operación de TensorFlow.
    """
    x, y = tf.py_function(func=load_numpy_file, 
                          inp=[x_path, y_path], 
                          Tout=[tf.float32, tf.float32])
    
    # IMPORTANTE: Al usar py_function se pierde la información de las dimensiones (Shape).
    # Hay que establecerlas manualmente o la red no sabrá qué tamaño esperar.
    # INPUT_SHAPE viene de config.py: (1025, 517, 2)
    x.set_shape(INPUT_SHAPE)
    
    # La salida (Máscara) tiene las mismas dimensiones espaciales pero 1 solo canal
    # Shape: (1025, 517, 1)
    y.set_shape((INPUT_SHAPE[0], INPUT_SHAPE[1], NUM_CHANNELS))
    
    return x, y

def get_dataset(subset='train', batch_size=BATCH_SIZE, shuffle=True):
    """
    Crea el pipeline de datos de alto rendimiento.
    """
    # 1. Buscar todos los archivos en disco
    x_dir = os.path.join(PROCESSED_DATA_DIR, subset, 'X')
    y_dir = os.path.join(PROCESSED_DATA_DIR, subset, 'Y')
    
    # Usamos glob para listar archivos. Ordenamos para asegurar que X e Y coinciden
    x_files = sorted(glob.glob(os.path.join(x_dir, '*.npy')))
    y_files = sorted(glob.glob(os.path.join(y_dir, '*.npy')))
    
    # Verificación de seguridad
    if len(x_files) == 0:
        raise ValueError(f"❌ No se encontraron datos en {x_dir}. ¿Corriste preprocess_data.py?")
    if len(x_files) != len(y_files):
        raise ValueError(f"❌ Desajuste: {len(x_files)} inputs vs {len(y_files)} targets.")
        
    print(f"📊 Dataset '{subset}': Cargando {len(x_files)} muestras...")

    # 2. Crear Dataset de rutas de archivo
    dataset = tf.data.Dataset.from_tensor_slices((x_files, y_files))
    
    # 3. Barajar (Shuffle) - Vital para que la red aprenda bien
    # Solo barajamos si es entrenamiento
    if shuffle:
        # Buffer size: Cuántos archivos mantiene en memoria para mezclar. 
        # 1000 es un buen equilibrio para no saturar la RAM.
        dataset = dataset.shuffle(buffer_size=2000)
    
    # 4. Carga Paralela (Map)
    # num_parallel_calls=tf.data.AUTOTUNE hace que TF decida cuántos CPUs usar
    dataset = dataset.map(tf_load_wrapper, num_parallel_calls=tf.data.AUTOTUNE)
    
    # 5. Batching (Agrupar)
    dataset = dataset.batch(batch_size)
    
    # 6. Prefetching (La clave de la velocidad en GPU)
    # Mientras la GPU entrena el Batch N, la CPU va preparando el Batch N+1 en fondo.
    dataset = dataset.prefetch(buffer_size=tf.data.AUTOTUNE)
    
    return dataset

# Bloque de prueba rápida
if __name__ == "__main__":
    print("🧪 Probando el Data Loader...")
    try:
        ds = get_dataset('train', batch_size=4)
        for x, y in ds.take(1):
            print(f"✅ Batch cargado correctamente:")
            print(f"   - Input Shape (Batch, Freq, Time, Ch): {x.shape}")
            print(f"   - Target Shape (Batch, Freq, Time, Ch): {y.shape}")
            print(f"   - Tipo de datos: {x.dtype}")
    except Exception as e:
        print(f"❌ Error probando el dataset: {e}")