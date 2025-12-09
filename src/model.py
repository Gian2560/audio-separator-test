import tensorflow as tf
from tensorflow.keras import layers, models, regularizers, Input, Model

# --- CONFIGURACIÓN ---
# Ajusta esto si quieres usar 'imagenet' (3 canales) o entrenar de cero (None)
WEIGHTS = None 

def sepconv_bn_relu(x, filters, k=3, s=1, l2_reg=2e-5):
    """Bloque de convolución separable con BatchNormalization y ReLU"""
    x = layers.SeparableConv2D(filters, k, strides=s, padding='same',
                               use_bias=False,
                               depthwise_regularizer=regularizers.l2(l2_reg),
                               pointwise_regularizer=regularizers.l2(l2_reg))(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    return x

def ASPP(x, filters=256, l2_reg=2e-5):
    """Atrous Spatial Pyramid Pooling modificado para Audio"""
    # Rama 1: 1x1 conv
    y1 = sepconv_bn_relu(x, filters, k=1, l2_reg=l2_reg)

    # Ramas Dilatadas (Tasas ajustadas para espectrogramas: 6, 12, 18)
    y2 = layers.SeparableConv2D(filters, 3, padding='same', dilation_rate=6, use_bias=False,
                                depthwise_regularizer=regularizers.l2(l2_reg),
                                pointwise_regularizer=regularizers.l2(l2_reg))(x)
    y2 = layers.BatchNormalization()(y2)
    y2 = layers.ReLU()(y2)

    y3 = layers.SeparableConv2D(filters, 3, padding='same', dilation_rate=12, use_bias=False,
                                depthwise_regularizer=regularizers.l2(l2_reg),
                                pointwise_regularizer=regularizers.l2(l2_reg))(x)
    y3 = layers.BatchNormalization()(y3)
    y3 = layers.ReLU()(y3)

    y4 = layers.SeparableConv2D(filters, 3, padding='same', dilation_rate=18, use_bias=False,
                                depthwise_regularizer=regularizers.l2(l2_reg),
                                pointwise_regularizer=regularizers.l2(l2_reg))(x)
    y4 = layers.BatchNormalization()(y4)
    y4 = layers.ReLU()(y4)

    # Rama Global Average Pooling
    shape = x.shape
    y5 = layers.GlobalAveragePooling2D()(x)
    y5 = layers.Reshape((1, 1, y5.shape[-1]))(y5)
    y5 = sepconv_bn_relu(y5, filters, k=1, l2_reg=l2_reg)
    
    # Upsample seguro para recuperar tamaño antes de concatenar
    y5 = layers.UpSampling2D(size=(shape[1], shape[2]), interpolation='bilinear')(y5)

    # Concatenar todos los branches
    y = layers.Concatenate()([y1, y2, y3, y4, y5])

    # Proyección final
    y = sepconv_bn_relu(y, filters, k=1, l2_reg=l2_reg)
    return y

def decoder(aspp_out, low_level_features, input_shape, num_classes=1, l2_reg=2e-5):
    """Decodificador DeepLabV3+ corregido para Keras Functional API"""
    
    # 1. Procesar características de bajo nivel (Backbone)
    low_level_features = layers.Conv2D(48, 1, padding='same', use_bias=False,
                                       kernel_regularizer=regularizers.l2(l2_reg))(low_level_features)
    low_level_features = layers.BatchNormalization()(low_level_features)
    low_level_features = layers.ReLU()(low_level_features)

    # 2. Upsample de la salida del ASPP (CORREGIDO)
    # Usamos una capa Lambda para calcular el tamaño dinámicamente durante el flujo
    # Esto evita el error "KerasTensor cannot be used as input to TensorFlow function"
    def resize_to_match(inputs):
        source, target = inputs
        # Obtenemos las dimensiones (H, W) del tensor objetivo
        target_size = tf.shape(target)[1:3] 
        return tf.image.resize(source, target_size)

    # Envolvemos la operación en una capa Lambda que recibe [fuente, destino]
    aspp_out_resized = layers.Lambda(resize_to_match, name="resize_match_low_level")([aspp_out, low_level_features])

    # 3. Concatenar (Skip Connection)
    x = layers.Concatenate()([aspp_out_resized, low_level_features])

    # 4. Refinamiento
    x = sepconv_bn_relu(x, 256, 3, l2_reg=l2_reg)
    x = sepconv_bn_relu(x, 256, 3, l2_reg=l2_reg)

    # 5. Upsample FINAL al tamaño original de entrada
    # Aquí usamos layers.Resizing porque input_shape son números fijos (enteros), no tensores
    x = layers.Resizing(input_shape[0], input_shape[1], interpolation="bilinear", name="final_resize")(x)

    # 6. Salida (MÁSCARA BINARIA)
    x = layers.Conv2D(num_classes, 1, padding='same', activation='sigmoid', dtype='float32')(x)
    
    return x

def build_deeplab_audio(input_shape, num_classes=1, backbone='large', l2_reg=2e-5):
    """
    Construye el modelo DeepLabV3+ adaptado para Audio.
    input_shape: (Freq_bins, Time_frames, Channels) -> Ej: (1024, 128, 2)
    """
    inputs = Input(shape=input_shape)
    
    # --- ADAPTADOR DE CANALES ---
    # Si usamos weights='imagenet', MobileNet exige 3 canales.
    # Si input es stereo (2 canales), añadimos un canal dummy o proyectamos.
    if WEIGHTS == 'imagenet' and input_shape[-1] != 3:
        x = layers.Conv2D(3, (1, 1), padding='same', name='stereo_to_rgb_adapter')(inputs)
    else:
        x = inputs

    # --- BACKBONE (MobileNetV3) ---
    if backbone == 'large':
        # MobileNetV3Large (Mejor para A6000)
        base = tf.keras.applications.MobileNetV3Large(
            input_tensor=x, include_top=False, weights=WEIGHTS, minimalistic=True)
        # Capas sugeridas para Large: 'expanded_conv_3_add' (Low level) y Salida final
        low_level_layer_name = 'expanded_conv_3_add' 
    else:
        # MobileNetV3Small (Más rápido en celular)
        base = tf.keras.applications.MobileNetV3Small(
            input_tensor=x, include_top=False, weights=WEIGHTS, minimalistic=True)
        low_level_layer_name = 'expanded_conv_2_add'

    # Extraer características
    encoder_output = base.output
    
    # Manejo de error por si cambia el nombre de la capa en versiones de TF
    try:
        low_level_features = base.get_layer(low_level_layer_name).output
    except ValueError:
        print(f"⚠️ Advertencia: Capa {low_level_layer_name} no encontrada. Usando la primera capa convolucional.")
        low_level_features = base.layers[1].output

    # --- ASPP ---
    aspp_out = ASPP(encoder_output, filters=256, l2_reg=l2_reg)

    # --- DECODER ---
    # Pasamos input_shape para que sepa a qué tamaño volver al final
    model_output = decoder(aspp_out, low_level_features, 
                           input_shape=input_shape, 
                           num_classes=num_classes, 
                           l2_reg=l2_reg)

    model = Model(inputs=inputs, outputs=model_output, name=f"DeepLabV3Plus_{backbone}")
    return model