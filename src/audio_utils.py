# Funciones de STFT y ISTFT

import librosa
import numpy as np
import tensorflow as tf
from src.config import *

def load_audio(file_path):
    """Carga un archivo de audio y lo convierte al Sample Rate deseado."""
    try:
        # mono=False para mantener estéreo
        audio, _ = librosa.load(file_path, sr=SAMPLE_RATE, mono=False)
        
        # Si el audio es mono (1 canal), lo duplicamos a estéreo
        if audio.ndim == 1:
            audio = np.stack([audio, audio])
            
        return audio
    except Exception as e:
        print(f"❌ Error cargando {file_path}: {e}")
        return None

def wav_to_spectrogram(audio):
    """
    Convierte Waveform (Audio) -> Espectrograma (Imagen).
    Retorna: Magnitud (para la red) y Fase (para reconstruir).
    """
    # audio shape: (2, n_samples) -> Librosa espera (n_samples,) por canal
    
    # Procesar Canal Izquierdo (0) y Derecho (1) por separado
    spectrograms = []
    phases = []
    
    for channel in range(audio.shape[0]):
        # STFT: Short-Time Fourier Transform
        # Usamos padding='reflect' para evitar bordes duros
        stft = librosa.stft(audio[channel], n_fft=N_FFT, hop_length=HOP_LENGTH)
        
        # Separar Magnitud y Fase
        magnitude = np.abs(stft)
        phase = np.angle(stft)
        
        spectrograms.append(magnitude)
        phases.append(phase)
        
    # Stack para tener shape (Freq, Time, 2)
    # Transponemos para que coincida con TensorFlow: (Freq, Time, Channels)
    magnitude_stack = np.stack(spectrograms, axis=-1)
    phase_stack = np.stack(phases, axis=-1)
    
    return magnitude_stack, phase_stack

def spectrogram_to_wav(magnitude, phase):
    """
    Convierte Espectrograma (Imagen) -> Waveform (Audio).
    Usa la magnitud predicha por la IA y la fase original.
    """
    reconstructed_channels = []
    
    for channel in range(magnitude.shape[-1]):
        # Recuperar número complejo: Mag * e^(i*Fase)
        stft_channel = magnitude[:, :, channel] * np.exp(1j * phase[:, :, channel])
        
        # ISTFT: Inverse Short-Time Fourier Transform
        audio_channel = librosa.istft(stft_channel, hop_length=HOP_LENGTH)
        reconstructed_channels.append(audio_channel)
        
    return np.stack(reconstructed_channels)

def pad_or_trim(audio, target_samples):
    """Asegura que el audio tenga exactamente la longitud necesaria."""
    if audio is None: return None
    
    current_samples = audio.shape[1]
    
    if current_samples < target_samples:
        # Rellenar con ceros al final
        padding = target_samples - current_samples
        audio = np.pad(audio, ((0, 0), (0, padding)), mode='constant')
    else:
        # Cortar lo que sobra
        audio = audio[:, :target_samples]
        
    return audio