import numpy as np
import pandas as pd
from pathlib import Path
import joblib
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks, optimizers

# ================================================================
# 1) إعداد المسارات (نفس الـ LSTM تماماً)
# ================================================================
BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

MODEL_READY_PATH = PROCESSED_DIR / "model_ready_dataset.csv"
F_SCALER_PATH = MODELS_DIR / "feature_scaler.pkl"
T_SCALER_PATH = MODELS_DIR / "target_scaler.pkl"

# ================================================================
# 2) الإعدادات التقنية (نفس ظروف التجربة - Workflow Step 6 & 7)
# ================================================================
WINDOW_SIZE = 24
HORIZONS = [1, 3, 24]

FEATURE_COLS = [
    "DNI (Wh/m2)", "DHI (Wh/m2)",
    "Air Temperature (C°)", "Relative Humidity (%)", "WS_final",
    "hour_sin", "hour_cos", "month_sin", "month_cos"
]
TARGET_COL = "GHI (Wh/m2)"

BATCH_SIZE = 64
EPOCHS = 50
LR = 1e-3

SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)


# ================================================================
# 3) الدوال المساعدة
# ================================================================
def create_sliding_window(df, feature_cols, target_col, window_size, horizon):
    X, y = [], []
    v_X = df[feature_cols].values
    v_y = df[target_col].values
    for i in range(len(df) - window_size - horizon + 1):
        X.append(v_X[i:i + window_size])
        y.append(v_y[i + window_size + horizon - 1])
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)


def build_gru_model(input_shape):
    """
    بناء موديل GRU مطابق لهيكل الـ LSTM:
    - تم استبدال LSTM بـ GRU فقط حسب شروط Phase 2.
    - الحفاظ على Dropout و Softplus.
    """
    model = models.Sequential([
        layers.Input(shape=input_shape),

        # الطبقة الأولى GRU
        layers.GRU(128, return_sequences=True),
        layers.Dropout(0.2),

        # الطبقة الثانية GRU
        layers.GRU(64),
        layers.Dropout(0.2),

        # طبقة كثيفة (نفس الـ LSTM)
        layers.Dense(32, activation="relu"),

        # المخرج (Softplus لضمان القيم الموجبة)
        layers.Dense(1, activation="softplus")
    ])

    model.compile(
        optimizer=optimizers.Adam(learning_rate=LR),
        loss="mse",
        metrics=["mae", tf.keras.metrics.RootMeanSquaredError(name="rmse")]
    )
    return model


# ================================================================
# 4) تحميل البيانات والتقسيم الزمني (70:10:20 - Workflow Step 3)
# ================================================================
print("📖 Loading dataset for GRU training...")
df = pd.read_csv(MODEL_READY_PATH)
f_scaler = joblib.load(F_SCALER_PATH)
t_scaler = joblib.load(T_SCALER_PATH)

# التحجيم
df[FEATURE_COLS] = f_scaler.transform(df[FEATURE_COLS])
df[[TARGET_COL]] = t_scaler.transform(df[[TARGET_COL]])

# التقسيم الزمني الصارم (Chronological Split)
n = len(df)
train_end = int(n * 0.70)
val_end = int(n * 0.80)

train_df = df.iloc[:train_end]
val_df = df.iloc[train_end:val_end]

# ================================================================
# 5) حلقة التدريب (Training Loop)
# ================================================================
for h in HORIZONS:
    print("\n" + "=" * 60)
    print(f"🚀 Training GRU Model (Horizon = {h} hour(s))")

    X_train, y_train = create_sliding_window(train_df, FEATURE_COLS, TARGET_COL, WINDOW_SIZE, h)
    X_val, y_val = create_sliding_window(val_df, FEATURE_COLS, TARGET_COL, WINDOW_SIZE, h)

    model = build_gru_model(input_shape=(WINDOW_SIZE, len(FEATURE_COLS)))

    # الإعدادات (EarlyStopping)
    cbs = [
        callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True),
        callbacks.ReduceLROnPlateau(monitor="val_loss", patience=5, factor=0.5, min_lr=1e-5),
        callbacks.ModelCheckpoint(
            filepath=str(MODELS_DIR / f"best_gru_h{h}.keras"),
            monitor="val_loss",
            save_best_only=True
        )
    ]

    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=cbs,
        verbose=1
    )

    # حفظ الموديل النهائي
    final_path = MODELS_DIR / f"gru_h{h}.keras"
    model.save(final_path)
    print(f"✅ Saved GRU model: {final_path}")

print("\n🎉 Phase 2: GRU Training completed under identical conditions!")