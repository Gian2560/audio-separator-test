import numpy as np
import librosa
import soundfile as sf
from src.config import *

# --- 1. GESTIÓN DE AUDIO (Carga y Padding) ---

def load_audio(file_path):
    """
    Carga un archivo de audio y asegura formato Estéreo (2, Samples).
    """
    try:
        # mono=False intenta mantener el formato original
        audio, _ = librosa.load(file_path, sr=SAMPLE_RATE, mono=False)
        
        # CASO 1: Si es Mono (1D array), lo duplicamos a Estéreo
        if audio.ndim == 1:
            audio = np.stack([audio, audio], axis=0)
            
        # CASO 2: Si viene transpuesto (Samples, 2), lo corregimos a (2, Samples)
        # Esto pasa a veces con ciertas librerías, es mejor prevenir.
        elif audio.shape[0] != NUM_CHANNELS and audio.shape[1] == NUM_CHANNELS:
            audio = audio.T
            
        return audio
    except Exception as e:
        print(f"❌ Error cargando {file_path}: {e}")
        return None

def pad_audio(audio, target_samples):
    """
    Asegura que el audio tenga exactamente la longitud necesaria.
    Si falta, rellena con silencio. Si sobra, corta.
    """
    if audio is None: return None
    
    current_samples = audio.shape[1]
    
    if current_samples < target_samples:
        # Rellenar con ceros al final en el eje del tiempo (axis 1)
        pad_width = target_samples - current_samples
        # ((0,0) para canales, (0, pad_width) para tiempo)
        audio = np.pad(audio, ((0, 0), (0, pad_width)), mode='constant')
        
    elif current_samples > target_samples:
        # Cortar lo que sobra
        audio = audio[:, :target_samples]
        
    return audio

# --- 2. CONVERSIÓN ESPECTROGRAMA (El corazón de DTTNet) ---

def wav_to_spectrogram(audio):
    """
    Convierte Waveform (2, Samples) -> Espectrograma (Freq, Time, 2).
    Retorna: Magnitud (para entrenar) y Fase (para reconstruir).
    """
    # Validación de seguridad: Asegurar entrada (2, Samples)
    if audio.shape[0] != NUM_CHANNELS and audio.shape[1] == NUM_CHANNELS:
        audio = audio.T

    spectrograms_mag = []
    spectrograms_phase = []
    
    # Procesar Canal Izquierdo (0) y Derecho (1)
    for ch in range(NUM_CHANNELS):
        # np.asfortranarray acelera librosa.stft significativamente
        stft = librosa.stft(
            np.asfortranarray(audio[ch]), 
            n_fft=N_FFT, 
            hop_length=HOP_LENGTH
        )
        
        # Separar Magnitud y Fase
        mag = np.abs(stft)
        phase = np.angle(stft)
        
        spectrograms_mag.append(mag)
        spectrograms_phase.append(phase)
        
    # Stack en el eje -1 para tener (Freq, Time, 2)
    # Esto es lo que espera tu DTTNet en TensorFlow
    spec_mag = np.stack(spectrograms_mag, axis=-1)
    spec_phase = np.stack(spectrograms_phase, axis=-1)
    
    return spec_mag, spec_phase

def spectrogram_to_wav(mag, phase):
    """
    Convierte Espectrograma (Freq, Time, 2) -> Waveform (2, Samples).
    Usa ISTFT para reconstruir el audio.
    """
    wavs = []
    
    # Iteramos sobre los canales (última dimensión)
    for ch in range(mag.shape[-1]):
        # Reconstruir número complejo: Magnitud * e^(i*Fase)
        stft = mag[:, :, ch] * np.exp(1j * phase[:, :, ch])
        
        # ISTFT
        wav = librosa.istft(stft, hop_length=HOP_LENGTH)
        wavs.append(wav)
        
    # Apilamos para tener (2, Samples)
    return np.stack(wavs, axis=0)

def save_wav(path, audio):
    """
    Guarda el audio en disco correctamente.
    Soundfile espera (Samples, Channels), así que transponemos.
    """
    # audio entra como (2, Samples) -> transponer a (Samples, 2)
    sf.write(path, audio.T, SAMPLE_RATE)