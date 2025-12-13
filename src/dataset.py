import tensorflow as tf
import os
import glob
import numpy as np
from src.config import *

def load_numpy_files(x_path, y_path):
    x = np.load(x_path.numpy()) 
    y = np.load(y_path.numpy()) 
    return x.astype(np.float32), y.astype(np.float32)

def tf_load_wrapper(x_path, y_path):
    # 1. Cargar datos
    x_raw, y_mask = tf.py_function(load_numpy_files, [x_path, y_path], [tf.float32, tf.float32])
    
    # 2. Asegurar formas
    x_raw.set_shape(INPUT_SHAPE)
    y_mask.set_shape(INPUT_SHAPE[:2] + (NUM_CHANNELS,))
    
    # 3. GENERAR EL TARGET REAL
    # Voz Real = Mezcla * Máscara
    y_target_spec = x_raw * y_mask
    
    # 4. COMPRESIÓN DE POTENCIA (Power Law Compression)
    # En lugar de Log, usamos raíz cuadrada (potencia 0.5).
    # Esto reduce el rango dinámico pero MANTIENE la linealidad aproximada para la máscara.
    # Mezcla^0.5 * Máscara ≈ Voz^0.5
    x_compressed = tf.pow(x_raw, 0.5)
    y_compressed = tf.pow(y_target_spec, 0.5)
    
    return x_compressed, y_compressed

def get_dataset(subset='train', batch_size=BATCH_SIZE, shuffle=True):
    # (El resto de la función es idéntico a lo que tenías, solo cambiamos el wrapper arriba)
    x_dir = os.path.join(PROCESSED_DATA_DIR, subset, 'X')
    y_dir = os.path.join(PROCESSED_DATA_DIR, subset, 'Y')
    x_files = sorted(glob.glob(os.path.join(x_dir, '*.npy')))
    y_files = sorted(glob.glob(os.path.join(y_dir, '*.npy')))
    
    if len(x_files) == 0: raise ValueError(f"❌ No hay datos en {x_dir}.")
    print(f"📊 Dataset '{subset}': Cargando {len(x_files)} muestras...")

    dataset = tf.data.Dataset.from_tensor_slices((x_files, y_files))
    dataset = dataset.map(tf_load_wrapper, num_parallel_calls=tf.data.AUTOTUNE) # Usa el nuevo wrapper
    dataset = dataset.cache()
    if shuffle: dataset = dataset.shuffle(buffer_size=1000)
    dataset = dataset.batch(batch_size)
    dataset = dataset.prefetch(buffer_size=tf.data.AUTOTUNE)
    
    return dataset