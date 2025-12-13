import tensorflow as tf
from tensorflow.keras import layers, models, Input

def TFC_TDF_v3(x, c, bf=8, k=3):
    """
    Bloque fundamental TFC-TDF v3.
    """
    # 1. TFC - Parte 1
    res = x
    x = layers.Conv2D(c, k, padding='same', activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(c, k, padding='same', activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(c, k, padding='same', activation='relu')(x)
    x = layers.BatchNormalization()(x)
    
    # 2. TDF (Time-Distributed Fully-connected)
    # Permutamos para operar sobre Frecuencia: (B, T, C, F)
    x_tdf = layers.Permute((2, 3, 1))(x)
    
    target_f = x.shape[1] 
    if target_f is None: target_f = 1025 
    mid_f = target_f // bf
    
    x_tdf = layers.Dense(mid_f, activation='relu')(x_tdf)
    x_tdf = layers.Dense(target_f, activation='relu')(x_tdf)
    
    # Volvemos a (B, F, T, C)
    x_tdf = layers.Permute((3, 1, 2))(x_tdf)
    
    x = layers.Add()([x, x_tdf])
    
    # 3. TFC - Parte 2
    x = layers.Conv2D(c, k, padding='same', activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(c, k, padding='same', activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(c, k, padding='same', activation='relu')(x)
    x = layers.BatchNormalization()(x)
    
    x = layers.Add()([x, res])
    return x

def IDPM_Block(x, c, hidden_dim):
    """
    Bloque IDPM corregido usando TimeDistributed.
    Maneja inputs 4D aplicando LSTMs sobre ejes específicos.
    """
    # Input x: (Batch, Freq, Time, Channels)
    
    # --- RAMA 1: TIEMPO (Intra-Chunk) ---
    # Queremos procesar secuencias de Tiempo (T) para cada Frecuencia (F).
    # TimeDistributed iterará sobre el eje 1 (Freq).
    # Input interno a la LSTM será: (Batch, Time, Channels)
    
    r1 = layers.TimeDistributed(
        layers.GroupNormalization(groups=4, axis=-1)
    )(x)
    
    r1 = layers.TimeDistributed(
        layers.Bidirectional(layers.LSTM(hidden_dim, return_sequences=True))
    )(r1)
    
    r1 = layers.TimeDistributed(
        layers.Dense(c)
    )(r1)
    
    x = layers.Add()([x, r1])
    
    # --- RAMA 2: FRECUENCIA (Inter-Chunk) ---
    # Queremos procesar secuencias de Frecuencia (F) para cada instante de Tiempo (T).
    
    # 1. Permutamos para poner T en el eje que TimeDistributed va a iterar.
    # (B, F, T, C) -> (B, T, F, C)
    r2 = layers.Permute((2, 1, 3))(x)
    
    r2 = layers.TimeDistributed(
        layers.GroupNormalization(groups=4, axis=-1)
    )(r2)
    
    # Input interno a la LSTM será: (Batch, Freq, Channels)
    r2 = layers.TimeDistributed(
        layers.Bidirectional(layers.LSTM(hidden_dim, return_sequences=True))
    )(r2)
    
    r2 = layers.TimeDistributed(
        layers.Dense(c)
    )(r2)
    
    # 2. Permutamos de vuelta a (B, F, T, C)
    r2 = layers.Permute((2, 1, 3))(r2)
    
    x = layers.Add()([x, r2])
    
    return x

def build_dttnet(input_shape, num_classes=2, g=32, n_layers=3, repeats=4):
    """
    Construye DTTNet con Salida de Espectrograma (Masking Interno).
    Compatible con L1 Loss (MAE).
    """
    # Entrada: Espectrograma de la Mezcla (Batch, Freq, Time, Channels)
    inputs = Input(shape=input_shape, name="input_spectrogram")
    
    # --- ENCODER ---
    x = layers.Conv2D(g, 1, padding='same')(inputs)
    
    skip_connections = []
    
    for i in range(n_layers):
        x = TFC_TDF_v3(x, c=g * (i + 1))
        skip_connections.append(x)
        x = layers.Conv2D(g * (i + 2), 3, strides=2, padding='same')(x)
    
    # --- LATENT ---
    x = TFC_TDF_v3(x, c=g * (n_layers + 1))
    
    # IDPM (RNNs)
    hidden_dim = (g * (n_layers + 1)) // 2 
    for _ in range(repeats):
        x = IDPM_Block(x, c=g * (n_layers + 1), hidden_dim=hidden_dim)
        
    # --- DECODER ---
    for i in range(n_layers - 1, -1, -1):
        x = layers.Conv2DTranspose(g * (i + 1), 3, strides=2, padding='same')(x)
        
        skip = skip_connections[i]
        x = layers.Resizing(skip.shape[1], skip.shape[2])(x)
        x = layers.Concatenate()([x, skip])
        
        x = layers.Conv2D(g * (i + 1), 1, padding='same')(x)
        x = TFC_TDF_v3(x, c=g * (i + 1))
        
    # --- SALIDA DE MÁSCARA ---
    # Esto genera valores entre 0 y 1
    masks = layers.Conv2D(num_classes, 1, padding='same', activation='sigmoid', dtype='float32', name="mask_output")(x)
    
    # --- CAMBIO CRÍTICO: MULTIPLICACIÓN INTERNA ---
    # Salida = Máscara * Entrada
    # Esto convierte la máscara (0-1) en Espectrograma Real (0-Infinito)
    # Ahora la L1 Loss funcionará correctamente.
    
    outputs = layers.Multiply(name="spectrogram_output")([inputs, masks])
    
    model = models.Model(inputs=inputs, outputs=outputs, name="DTTNet_Spectrogram")
    return model