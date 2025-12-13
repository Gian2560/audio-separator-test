import os
import sys
import tensorflow as tf
from tensorflow.keras import mixed_precision # <--- IMPORTANTE
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau, TensorBoard
from datetime import datetime

# --- CONFIGURACIÓN DE RUTAS ---
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.config import *
from src.dataset import get_dataset
from src.model_dttnet import build_dttnet
from src.callbacks import SDRMetricCallback

def main():
    # 1. Configuración de Hardware (A6000)
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
            print(f"✅ GPUs detectadas: {len(gpus)}")
        except RuntimeError as e:
            print(e)

    # --- ACTIVAR MIXED PRECISION (Recomendación de GPT) ---
    # Esto hace que la A6000 vuele y use menos RAM, manteniendo precisión final en float32.
    policy = mixed_precision.Policy('mixed_float16')
    mixed_precision.set_global_policy(policy)
    print(f"⚡ Mixed Precision activado: {policy.name}")

    print("🚀 Preparando entrenamiento con DTTNet (SOTA + PowerLaw + L1)...")
    
    # 2. Cargar Datos
    # (dataset.py ya entrega compresión de potencia ^0.5, validado por GPT como "mejor que log")
    train_ds = get_dataset('train', batch_size=BATCH_SIZE)
    val_ds = get_dataset('test', batch_size=BATCH_SIZE, shuffle=False)

    # 3. Construir Modelo DTTNet
    print(f"🏗️ Construyendo Arquitectura DTTNet...")
    model = build_dttnet(
        input_shape=INPUT_SHAPE, 
        num_classes=NUM_CHANNELS,
        g=32,       
        n_layers=3, 
        repeats=4    
    )
    
    # 4. Compilar
    # GPT confirmó: "Loss = L1( target_spec , predicted_spec )" es CORRECTO.
    loss_fn = tf.keras.losses.MeanAbsoluteError()
    
    # Optimizador AdamW
    # Al usar mixed_precision, a veces es bueno asegurar que epsilon sea estable, pero default va bien.
    optimizer = tf.keras.optimizers.AdamW(learning_rate=2e-4)
    
    # IMPORTANTE: En mixed_precision, el loss scaling se maneja automáticamente en .fit() usualmente,
    # pero definimos jit_compile=False para evitar conflictos con RNNs complejos a veces.
    model.compile(
        optimizer=optimizer, 
        loss=loss_fn, 
        metrics=['mse'] 
    )
    
    model.summary()

    # 5. Callbacks
    run_id = datetime.now().strftime("%Y%m%d-%H%M_dttnet_powerlaw")
    
    callbacks = [
        ModelCheckpoint(
            filepath=os.path.join(CHECKPOINT_DIR, 'best_dttnet_model.keras'),
            monitor='val_loss',
            save_best_only=True,
            mode='min',
            verbose=1
        ),
        EarlyStopping(monitor='val_loss', patience=30, verbose=1, restore_best_weights=True),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=10, verbose=1, min_lr=1e-6),
        TensorBoard(log_dir=os.path.join(BASE_DIR, 'logs', run_id)),
        
        # Tu juez de calidad real
        SDRMetricCallback(validation_data=val_ds, batch_size=BATCH_SIZE)
    ]

    if not os.path.exists(CHECKPOINT_DIR):
        os.makedirs(CHECKPOINT_DIR)

    # 6. Entrenar
    print(f"\n🔥 Iniciando entrenamiento DTTNet por {EPOCHS} épocas...")
    print(f"   - Loss: L1 (MeanAbsoluteError)")
    print(f"   - Target: Espectrograma Real (Compresión ^0.5)")
    
    history = model.fit(
        train_ds,
        epochs=EPOCHS,
        validation_data=val_ds,
        callbacks=callbacks
    )
    
    print("✅ Entrenamiento finalizado.")
    final_path = os.path.join(CHECKPOINT_DIR, f'final_dttnet_{run_id}.keras')
    model.save(final_path)
    print(f"💾 Modelo final guardado en: {final_path}")

if __name__ == "__main__":
    main()