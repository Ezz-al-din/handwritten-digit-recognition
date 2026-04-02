from model import create_digit_cnn_model
from tensorflow import keras
import os

def train_digit_model():
    """Train CNN on MNIST dataset"""
    # 🔑 CREATE DIRECTORY BEFORE TRAINING STARTS
    os.makedirs('models', exist_ok=True)

    print("🚀 Loading MNIST dataset...")
    (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

    # Reshape and normalize
    x_train = x_train.reshape(-1, 28, 28, 1).astype('float32') / 255.0
    x_test = x_test.reshape(-1, 28, 28, 1).astype('float32') / 255.0

    print(f"📊 Training samples: {len(x_train)}")
    print(f"📊 Test samples: {len(x_test)}")

    # Create model
    model = create_digit_cnn_model()
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    print("\n📋 Model Architecture:")
    model.summary()

    callbacks = [
        keras.callbacks.EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True),
        keras.callbacks.ModelCheckpoint('models/digit_cnn_model.h5', monitor='val_accuracy', save_best_only=True, verbose=1),
        keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-7)
    ]

    print("\n🚀 Training model...")
    model.fit(
        x_train, y_train,
        epochs=15,
        batch_size=128,
        validation_split=0.2,
        callbacks=callbacks,
        verbose=1
    )

    print("\n📊 Evaluating on test set...")
    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
    print(f"✅ Test Accuracy: {test_acc:.4f}")
    print(f"✅ Test Loss: {test_loss:.4f}")

    print("\n💾 Model saved to: models/digit_cnn_model.h5")
    return model

if __name__ == "__main__":
    train_digit_model()