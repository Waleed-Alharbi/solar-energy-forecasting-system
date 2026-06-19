import numpy as np
import pandas as pd
from pathlib import Path
import joblib
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks, optimizers

# ================================================================
# 1) إعداد المسارات (نطابق نفس مسارات المشروع السابقة)
# ================================================================
BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

MODEL_READY_PATH = PROCESSED_DIR / "model_ready_dataset.csv"
F_SCALER_PATH = MODELS_DIR / "feature_scaler.pkl"
T_SCALER_PATH = MODELS_DIR / "target_scaler.pkl"

# ================================================================
# 2) الإعدادات التقنية (نفس ظروف التجربة لضمان عدالة المقارنة)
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


def build_cnn_lstm_model(input_shape):
    """
    بناء النموذج الهجين حسب متطلبات Workflow (Phase 3):
    Conv1D -> MaxPooling -> LSTM -> Dense (Softplus)
    """
    model = models.Sequential([
        layers.Input(shape=input_shape),

        # 🟢 1. طبقة الـ CNN (العدسة الذكية لاكتشاف التغيرات المفاجئة)
        layers.Conv1D(filters=64, kernel_size=3, activation="relu", padding="same"),

        # 🟡 2. طبقة الـ MaxPooling (الفلتر الصارم لأخذ أقوى الإشارات وتصغير البيانات)
        #layers.MaxPooling1D(pool_size=2),

        # 🔵 3. طبقات الـ LSTM (الذاكرة الاستراتيجية لقراءة مخرجات الـ CNN)
        layers.LSTM(64, return_sequences=True),
        layers.Dropout(0.2),
        layers.LSTM(32),
        layers.Dropout(0.2),

        # 🔴 4. طبقات المخرجات
        layers.Dense(32, activation="relu"),
        layers.Dense(1, activation="softplus")  # لضمان إشعاع موجب (فيزيائياً)
    ])

    model.compile(
        optimizer=optimizers.Adam(learning_rate=LR),
        loss="mse",
        metrics=["mae", tf.keras.metrics.RootMeanSquaredError(name="rmse")]
    )
    return model


# ================================================================
# 4) تحميل البيانات والتقسيم الزمني (70:10:20) - تطابق تام مع المنهجية
# ================================================================
print("📖 Loading dataset for CNN-LSTM Hybrid training...")
df = pd.read_csv(MODEL_READY_PATH)
f_scaler = joblib.load(F_SCALER_PATH)
t_scaler = joblib.load(T_SCALER_PATH)

# التحجيم بناءً على السكيلر المحفوظ مسبقاً
df[FEATURE_COLS] = f_scaler.transform(df[FEATURE_COLS])
df[[TARGET_COL]] = t_scaler.transform(df[[TARGET_COL]])

# التقسيم الزمني الصارم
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
    print(f"🚀 Training CNN-LSTM Hybrid Model (Horizon = {h} hour(s))")

    X_train, y_train = create_sliding_window(train_df, FEATURE_COLS, TARGET_COL, WINDOW_SIZE, h)
    X_val, y_val = create_sliding_window(val_df, FEATURE_COLS, TARGET_COL, WINDOW_SIZE, h)

    model = build_cnn_lstm_model(input_shape=(WINDOW_SIZE, len(FEATURE_COLS)))

    cbs = [
        callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True),
        callbacks.ReduceLROnPlateau(monitor="val_loss", patience=5, factor=0.5, min_lr=1e-5),
        callbacks.ModelCheckpoint(
            filepath=str(MODELS_DIR / f"best_cnn_lstm_h{h}.keras"),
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
    final_path = MODELS_DIR / f"cnn_lstm_h{h}.keras"
    model.save(final_path)
    print(f"✅ Saved CNN-LSTM model: {final_path}")

print("\n🎉 Phase 3: CNN-LSTM Training completed successfully!")