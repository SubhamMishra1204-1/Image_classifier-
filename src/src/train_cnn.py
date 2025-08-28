import tensorflow as tf
from tensorflow.keras import layers, models
from preprocess import create_datagens

def build_cnn(input_shape=(128,128,3), num_classes=120):
    model = models.Sequential([
        layers.Conv2D(32, (3,3), activation='relu', input_shape=input_shape),
        layers.MaxPooling2D(2,2),
        layers.Conv2D(64, (3,3), activation='relu'),
        layers.MaxPooling2D(2,2),
        layers.Conv2D(128, (3,3), activation='relu'),
        layers.MaxPooling2D(2,2),
        layers.Flatten(),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation='softmax')
    ])
    return model

if __name__ == "__main__":
    train_gen, val_gen, _ = create_datagens()

    model = build_cnn(num_classes=train_gen.num_classes)
    model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])

    history = model.fit(train_gen, validation_data=val_gen, epochs=20)

    model.save("models/cnn_dog_classifier.h5")
