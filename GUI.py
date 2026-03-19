# ======================================================
# FINAL PREDICTION (FRUIT + QUALITY)
# ======================================================

import cv2
import numpy as np
import tensorflow as tf
import json

# ========================
# LOAD MODEL
# ========================

model = tf.keras.models.load_model("fruit_quality_combined.h5", compile=False)

# ========================
# LOAD LABELS
# ========================

with open("fruit_map.json","r") as f:
    fruit_map = json.load(f)

CLASS_NAMES = list(fruit_map.keys())

# ========================
# LOAD IMAGE
# ========================

img = cv2.imread("FreshGrape (3)!.jpg")

img = cv2.resize(img,(224,224))
img = img/255.0
img = np.expand_dims(img,axis=0)

# ========================
# PREDICT
# ========================

fruit_pred, quality_pred = model.predict(img)

fruit_index = np.argmax(fruit_pred)
fruit_conf = np.max(fruit_pred)*100

fruit = CLASS_NAMES[fruit_index]

quality_prob = quality_pred[0][0]

if quality_prob < 0.5:
    quality = "Fresh"
    quality_conf = (1-quality_prob)*100
else:
    quality = "Rotten"
    quality_conf = quality_prob*100

# ========================
# OUTPUT
# ========================

print("\n====== RESULT ======")
print("Fruit :", fruit)
print("Fruit Confidence :", round(fruit_conf,2),"%")
print("Quality :", quality)
print("Quality Confidence :", round(quality_conf,2),"%")
print("====================")