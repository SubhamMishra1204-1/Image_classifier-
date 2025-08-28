import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras.models import load_model
from preprocess import create_datagens

if __name__ == "__main__":
    _, _, test_gen = create_datagens()
    model = load_model("models/cnn_dog_classifier.h5")

    preds = model.predict(test_gen)
    y_pred = preds.argmax(axis=1)
    y_true = test_gen.classes

    print(classification_report(y_true, y_pred, target_names=list(test_gen.class_indices.keys())))

    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10,8))
    sns.heatmap(cm, cmap="Blues", xticklabels=test_gen.class_indices.keys(), yticklabels=test_gen.class_indices.keys(), fmt="d")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix")
    plt.show()
