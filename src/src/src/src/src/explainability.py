import numpy as np, cv2, tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

def grad_cam(model, img_path, layer_name="block5_conv3"):
    img = image.load_img(img_path, target_size=(128,128))
    img_array = np.expand_dims(image.img_to_array(img)/255.0, axis=0)

    grad_model = tf.keras.models.Model([model.inputs], [model.get_layer(layer_name).output, model.output])
    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        loss = predictions[:, np.argmax(predictions[0])]
    grads = tape.gradient(loss, conv_outputs)[0]
    weights = tf.reduce_mean(grads, axis=(0,1))
    cam = np.dot(conv_outputs[0], weights.numpy())
    cam = cv2.resize(cam, (128,128))
    heatmap = np.maximum(cam, 0) / cam.max()

    heatmap = cv2.applyColorMap(np.uint8(255*heatmap), cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(cv2.cvtColor(np.uint8(img_array[0]*255), cv2.COLOR_RGB2BGR), 0.6, heatmap, 0.4, 0)
    return overlay
