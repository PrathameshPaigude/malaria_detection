import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

model = load_model("model/malaria_model.h5")

def predict_image(img_path):

    img = image.load_img(img_path, target_size=(224,224))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = img_array/255.0

    prediction = model.predict(img_array)

    if prediction[0][0] > 0.5:
        label = "Uninfected"
    else:
        label = "Parasitized"

    confidence = float(prediction[0][0])

    return label, confidence