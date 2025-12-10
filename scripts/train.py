# Script principal de entrenamiento

import os
import sys
import tensorflow as tf
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau, TensorBoard
from datetime import datetime
from tensorflow.keras import mixed_precision

# Truco para importar módulos desde src/
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.config import *
from src.dataset import get_dataset
from src.model import build_deeplab_audio


def main():
    # 1. Configuración de GPU (Evitar errores de memoria si hay fragmentación)
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
            print(f"✅ GPUs detectadas: {len(gpus)}")
        except RuntimeError as e:
            print(e)

    print("🚀 Preparando entrenamiento...")
    
    # 2. Cargar Datos (El Data Loader que creaste)
    # Usamos BATCH_SIZE de config.py (64 para tu A6000)
    train_ds = get_dataset('train', batch_size=BATCH_SIZE)
    val_ds = get_dataset('test', batch_size=BATCH_SIZE, shuffle=False)

    # 3. Construir Modelo
    # Usamos backbone='large' porque tienes una A6000. Si falla memoria, cambia a 'small'.
    print(f"🏗️ Construyendo DeepLabV3+ (Backbone: MobileNetV3-Large)...")
    model = build_deeplab_audio(
        input_shape=INPUT_SHAPE, 
        num_classes=NUM_CHANNELS,  # <--- CAMBIAR ESTO
        backbone='large'
    )
    
    # Compilar
    # Loss: Mean Absolute Error (MAE) es estándar para máscaras de audio (regresión de 0 a 1)
    optimizer = tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE)
    model.compile(optimizer=optimizer, loss='mean_absolute_error', metrics=['accuracy'])
    
    model.summary()

    # 4. Definir Callbacks (Los salvavidas)
    
    # Nombre único para guardar logs (ej: 20251209-1755_deeplab)
    run_id = datetime.now().strftime("%Y%m%d-%H%M")
    
    callbacks = [
        # Guardar solo el MEJOR modelo (si val_loss baja)
        ModelCheckpoint(
            filepath=os.path.join(CHECKPOINT_DIR, 'best_model_loss.keras'),
            monitor='val_loss',
            save_best_only=True,
            mode='min',
            verbose=1
        ),
        # Detener si no mejora en 40 épocas (paciencia)
        EarlyStopping(monitor='val_loss', patience=40, verbose=1, restore_best_weights=True),
        
        # Bajar Learning Rate si se estanca (Fine tuning automático)
        ReduceLROnPlateau(monitor='val_loss', factor=0.7, patience=8, verbose=1, min_lr=1e-5),
        
        # Gráficas para TensorBoard
        TensorBoard(log_dir=os.path.join(BASE_DIR, 'logs', run_id))
    ]

    # Crear carpeta de checkpoints si no existe
    if not os.path.exists(CHECKPOINT_DIR):
        os.makedirs(CHECKPOINT_DIR)

    # 5. ¡ENTRENAR! 🔥
    print(f"\n🔥 Iniciando entrenamiento por {EPOCHS} épocas...")
    print(f"   - Batch Size: {BATCH_SIZE}")
    print(f"   - Logs en: logs/{run_id}")
    
    history = model.fit(
        train_ds,
        epochs=EPOCHS,
        validation_data=val_ds,
        callbacks=callbacks
    )
    
    print("✅ Entrenamiento finalizado.")
    
    # Guardar modelo final
    final_path = os.path.join(CHECKPOINT_DIR, f'final_model_{run_id}.keras')
    model.save(final_path)
    print(f"💾 Modelo guardado en: {final_path}")

if __name__ == "__main__":
    main()