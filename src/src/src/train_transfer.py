import tensorflow as tf
from tensorflow.keras.applications import VGG16
from tensorflow.keras import layers, models
from preprocess import create_datagens

if __name__ == "__main__":
    train_gen, val_gen, _ = create_datagens()

    base_model = VGG16(weights="imagenet", include_top=False, input_shape=(128,128,3))
    base_model.trainable = False  # freeze weights

    model = models.Sequential([
        base_model,
        layers.Flatten(),
        layers.Dense(256, activation="relu"),
        layers.Dropout(0.5),
        layers.Dense(train_gen.num_classes, activation="softmax")
    ])

    model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
    history = model.fit(train_gen, validation_data=val_gen, epochs=10)

    model.save("models/vgg16_dog_classifier.h5")
