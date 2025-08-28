import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image

model = tf.keras.models.load_model("models/cnn_dog_classifier.h5")

def predict(img_path):
    img = image.load_img(img_path, target_size=(128,128))
    img_array = np.expand_dims(image.img_to_array(img)/255.0, axis=0)
    prediction = model.predict(img_array)
    return np.argmax(prediction)

if __name__ == "__main__":
    print(predict("sample_dog.jpg"))
