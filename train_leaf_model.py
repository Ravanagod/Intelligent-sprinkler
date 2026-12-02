
import json
from pathlib import Path
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

DATA_DIR = Path("data/synthetic")
MODEL_DIR = Path("models")
MODEL_DIR.mkdir(exist_ok=True)

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
SEED = 42

def main():
    if not DATA_DIR.exists():
        raise FileNotFoundError(
            "Create data/real_tomato and add labelled image folders."
        )

    classes = sorted([
        p.name for p in DATA_DIR.iterdir()
        if p.is_dir() and any(p.glob("*"))
    ])

    if len(classes) < 2:
        raise ValueError("At least two disease classes with images are required.")

    print("Training classes:", classes)

    train_ds = tf.keras.utils.image_dataset_from_directory(
        DATA_DIR,
        validation_split=0.2,
        subset="training",
        seed=SEED,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="int"
    )

    val_ds = tf.keras.utils.image_dataset_from_directory(
        DATA_DIR,
        validation_split=0.2,
        subset="validation",
        seed=SEED,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="int"
    )

    class_names = train_ds.class_names

    if class_names != classes:
        print("Using dataset class order:", class_names)

    train_ds = train_ds.prefetch(tf.data.AUTOTUNE)
    val_ds = val_ds.prefetch(tf.data.AUTOTUNE)

    augmentation = models.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.12),
        layers.RandomZoom(0.15),
        layers.RandomContrast(0.15)
    ])

    base = MobileNetV2(
        input_shape=(224, 224, 3),
        include_top=False,
        weights="imagenet"
    )
    base.trainable = False

    inputs = layers.Input(shape=(224, 224, 3))
    x = augmentation(inputs)
    x = layers.Rescaling(
        scale=1.0 / 127.5,
        offset=-1
    )(x)

    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.35)(x)
    outputs = layers.Dense(
        len(class_names),
        activation="softmax"
    )(x)

    model = models.Model(inputs, outputs)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    callbacks = [
        EarlyStopping(
            monitor="val_loss",
            patience=4,
            restore_best_weights=True
        ),
        ModelCheckpoint(
            MODEL_DIR / "leaf_disease_model.keras",
            monitor="val_loss",
            save_best_only=True
        )
    ]

    print("\nPHASE 1: Training MobileNetV2 classifier")

    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=12,
        callbacks=callbacks
    )

    print("\nPHASE 2: Fine-tuning final feature layers")

    base.trainable = True

    for layer in base.layers[:-30]:
        layer.trainable = False

    # Keep batch normalization stable during fine-tuning.
    for layer in base.layers:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.00001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=5,
        callbacks=callbacks
    )

    model.save(MODEL_DIR / "leaf_disease_model.keras")

    with open(MODEL_DIR / "class_names.json", "w") as f:
        json.dump(class_names, f, indent=4)

    loss, accuracy = model.evaluate(val_ds)

    print("\nTRAINING COMPLETED")
    print("Validation accuracy:", round(accuracy * 100, 2), "%")
    print("Classes:", class_names)
    print("Saved model:", MODEL_DIR / "leaf_disease_model.keras")

if __name__ == "__main__":
    main()
