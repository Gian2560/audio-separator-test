import tensorflow as tf
from tensorflow.keras.callbacks import Callback

class SDRMetricCallback(Callback):
    def __init__(self, validation_data, batch_size=8):
        super().__init__()
        self.validation_data = validation_data
        self.batch_size = batch_size

    def on_epoch_end(self, epoch, logs=None):
        # Tomamos un lote de validación
        for x_val, y_val in self.validation_data.take(1):
            
            # 1. Predicción
            y_pred = self.model.predict(x_val, verbose=0)
            
            # --- CORRECCIÓN DE TIPO DE DATOS (CRÍTICO PARA MIXED PRECISION) ---
            # Convertimos explícitamente a float32 para evitar el error "Half Tensor"
            y_val = tf.cast(y_val, tf.float32)
            y_pred = tf.cast(y_pred, tf.float32)
            
            # 2. Revertir la compresión de potencia (Elevar al cuadrado)
            y_true_linear = tf.square(y_val)
            y_pred_linear = tf.square(y_pred)
            
            # 3. Calcular SDR (Signal-to-Distortion Ratio)
            # Numerador: Energía de la señal real
            numerator = tf.reduce_sum(tf.square(y_true_linear), axis=[1, 2, 3])
            
            # Denominador: Energía del error (Ruido)
            denominator = tf.reduce_sum(tf.square(y_true_linear - y_pred_linear), axis=[1, 2, 3])
            
            # Fórmula Logarítmica (dB)
            # Agregamos 1e-7 para evitar división por cero
            sdr_batch = 10.0 * tf.math.log(numerator / (denominator + 1e-7)) / tf.math.log(10.0)
            
            # Promedio del batch
            mean_sdr = tf.reduce_mean(sdr_batch)
            
            print(f"\n🎧 SDR Estimado (dB): {mean_sdr:.4f}")
            
            # Guardar en logs para TensorBoard
            logs['val_sdr'] = mean_sdr