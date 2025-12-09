# Script para convertir Audio -> NPY

import os
import sys
import numpy as np
import musdb
import tensorflow as tf
from tqdm import tqdm

# Truco para importar módulos de src/ desde scripts/
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.config import *
from src.audio_utils import wav_to_spectrogram

def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)

def process_track(track, output_dir, subset):
    """
    Toma una canción de MUSDB, la corta en segmentos y guarda los espectrogramas.
    """
    # 1. Definir instrumentos a separar (en tu caso: Vocals vs Accompaniment)
    # mixture = La canción completa
    # vocals = La voz
    # accompaniment = Todo lo demás (batería + bajo + otros)
    
    # MUSDB entrega audio en shape (samples, 2)
    mixture_audio = track.audio.T  # Transponemos a (2, samples) para nuestro audio_utils
    vocals_audio = track.targets['vocals'].audio.T
    
    # El acompañamiento es la suma del resto, o la resta: Mix - Vocals
    # A veces es mejor sumar las fuentes explícitamente para evitar errores de fase
    accompaniment_audio = track.targets['drums'].audio.T + \
                          track.targets['bass'].audio.T + \
                          track.targets['other'].audio.T

    # 2. Calcular cuántos segmentos caben
    samples_per_segment = int(SAMPLE_RATE * DURATION)
    total_samples = mixture_audio.shape[1]
    
    # 3. Iterar y cortar (Sliding Window)
    # Usamos un pequeño overlap si quieres, pero por ahora cortes limpios
    num_segments = total_samples // samples_per_segment
    
    for i in range(num_segments):
        start = i * samples_per_segment
        end = start + samples_per_segment
        
        # Cortar audio
        chunk_mix = mixture_audio[:, start:end]
        chunk_voc = vocals_audio[:, start:end]
        chunk_acc = accompaniment_audio[:, start:end]
        
        # 4. Convertir a Espectrograma (La parte matemática pesada)
        # Retorna (Freq, Time, Channels)
        # Solo necesitamos la MAGNITUD para entrenar (la fase se descarta por ahora)
        spec_mix, _ = wav_to_spectrogram(chunk_mix)
        spec_voc, _ = wav_to_spectrogram(chunk_voc)
        # spec_acc, _ = wav_to_spectrogram(chunk_acc) # Opcional si quieres entrenar eso tmb
        
        # 5. Generar la MÁSCARA IDEAL (Ground Truth)
        # La máscara es: ¿Cuánto de la voz hay en la mezcla?
        # Fórmula: |Voz| / (|Voz| + |Acompañamiento|)
        # Agregamos un epsilon pequeño para evitar división por cero
        epsilon = 1e-7
        # Necesitamos calcular la magnitud del acompañamiento para la fórmula correcta
        spec_acc, _ = wav_to_spectrogram(chunk_acc)
        
        mask_vocals = np.abs(spec_voc) / (np.abs(spec_voc) + np.abs(spec_acc) + epsilon)
        
        # 6. Guardar en disco
        # Nombre único: cancion_segmento.npy
        filename = f"{track.name}_{i:03d}.npy"
        
        # Guardamos X (Input: Mezcla) e Y (Target: Máscara Voz)
        save_path_x = os.path.join(output_dir, subset, 'X', filename)
        save_path_y = os.path.join(output_dir, subset, 'Y', filename)
        
        np.save(save_path_x, spec_mix.astype(np.float32)) # float32 para ahorrar espacio
        np.save(save_path_y, mask_vocals.astype(np.float32))

def main():
    print(f"🚀 Iniciando pre-procesamiento de datos...")
    print(f"   - Dataset: {RAW_DATA_DIR}")
    print(f"   - Output: {PROCESSED_DATA_DIR}")
    
    # Verificar si existe el dataset
    if not os.path.exists(RAW_DATA_DIR):
        print(f"❌ ERROR: No encuentro MUSDB18 en {RAW_DATA_DIR}")
        print("   Ejecuta el paso de descarga en el README.")
        return

    # Inicializar MUSDB
    # is_wav=True porque descargaste la versión HQ
    mus = musdb.DB(root=RAW_DATA_DIR, is_wav=True)
    
    # Crear carpetas de salida
    for subset in ['train', 'test']:
        ensure_dir(os.path.join(PROCESSED_DATA_DIR, subset, 'X'))
        ensure_dir(os.path.join(PROCESSED_DATA_DIR, subset, 'Y'))

    # Procesar TRAIN
    print("\n📦 Procesando conjunto de ENTRENAMIENTO (Train)...")
    tracks_train = mus.load_mus_tracks(subsets=['train'])
    for track in tqdm(tracks_train):
        process_track(track, PROCESSED_DATA_DIR, 'train')

    # Procesar TEST
    print("\n📦 Procesando conjunto de PRUEBA (Test)...")
    tracks_test = mus.load_mus_tracks(subsets=['test'])
    for track in tqdm(tracks_test):
        process_track(track, PROCESSED_DATA_DIR, 'test')

    print("\n✅ ¡Pre-procesamiento terminado! Los datos están listos para la A6000.")

if __name__ == "__main__":
    main()