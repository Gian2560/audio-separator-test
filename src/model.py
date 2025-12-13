import tensorflow as tf
from tensorflow.keras import layers, models, regularizers, Input

# --- CONFIGURACIÓN ---
# Regularización suave para evitar overfitting
REG_FACTOR = 1e-4
DROPOUT_RATE = 0.3 # 30% de apagado en el cuello de botella

def conv_block(x, filters, kernel_size=3, strides=1, l2_reg=REG_FACTOR):
    """
    Bloque ligero tipo MobileNet:
    SeparableConv2D -> BatchNorm -> ReLU
    """
    x = layers.SeparableConv2D(filters, kernel_size, strides=strides, padding='same',
                               use_bias=False,
                               depthwise_regularizer=regularizers.l2(l2_reg),
                               pointwise_regularizer=regularizers.l2(l2_reg))(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    
    # Segunda convolución para mezclar características
    x = layers.SeparableConv2D(filters, kernel_size, strides=1, padding='same',
                               use_bias=False,
                               depthwise_regularizer=regularizers.l2(l2_reg),
                               pointwise_regularizer=regularizers.l2(l2_reg))(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    return x

def build_unet_audio(input_shape, num_classes=2):
    """
    Construye una U-Net Ligera optimizada para separación de audio.
    """
    inputs = Input(shape=input_shape)

    # --- ENCODER (Bajada) ---
    # Guardamos c1, c2... para las conexiones de salto (Skip Connections)
    
    # Nivel 1
    c1 = conv_block(inputs, 32)
    p1 = layers.MaxPooling2D((2, 2))(c1)

    # Nivel 2
    c2 = conv_block(p1, 64)
    p2 = layers.MaxPooling2D((2, 2))(c2)

    # Nivel 3
    c3 = conv_block(p2, 128)
    p3 = layers.MaxPooling2D((2, 2))(c3)

    # Nivel 4
    c4 = conv_block(p3, 256)
    p4 = layers.MaxPooling2D((2, 2))(c4)

    # --- BOTTLENECK (El Cuello de Botella) ---
    c5 = conv_block(p4, 512)
    c5 = layers.Dropout(DROPOUT_RATE)(c5) # Dropout anti-overfitting

    # --- DECODER (Subida + Skip Connections) ---
    
    # Subida 1
    u6 = layers.UpSampling2D((2, 2))(c5)
    # Resizing de seguridad: Asegura que el tamaño coincida con c4 aunque sea impar
    u6 = layers.Resizing(c4.shape[1], c4.shape[2], interpolation='bilinear')(u6)
    u6 = layers.Concatenate()([u6, c4]) # <--- ¡LA CLAVE DE LA CALIDAD!
    c6 = conv_block(u6, 256)

    # Subida 2
    u7 = layers.UpSampling2D((2, 2))(c6)
    u7 = layers.Resizing(c3.shape[1], c3.shape[2], interpolation='bilinear')(u7)
    u7 = layers.Concatenate()([u7, c3])
    c7 = conv_block(u7, 128)

    # Subida 3
    u8 = layers.UpSampling2D((2, 2))(c7)
    u8 = layers.Resizing(c2.shape[1], c2.shape[2], interpolation='bilinear')(u8)
    
    u8 = layers.Concatenate()([u8, c2])
    c8 = conv_block(u8, 64)

    # Subida 4
    u9 = layers.UpSampling2D((2, 2))(c8)
    u9 = layers.Resizing(c1.shape[1], c1.shape[2], interpolation='bilinear')(u9)
    u9 = layers.Concatenate()([u9, c1])
    c9 = conv_block(u9, 32)

    # --- SALIDA ---
    # Máscara binaria (0 a 1)
    outputs = layers.Conv2D(num_classes, 1, padding='same', activation='sigmoid', dtype='float32')(c9)

    model = models.Model(inputs=inputs, outputs=outputs, name="Mobile_UNet_Audio")
    return model