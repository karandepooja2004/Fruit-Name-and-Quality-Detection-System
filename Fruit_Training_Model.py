# ======================================================
# MULTI-TASK MODEL (FRUIT + QUALITY)
# ======================================================

import tensorflow as tf
import numpy as np
import os
import json
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# ==========================
# PATH
# ==========================

DATASET = r"D:\Fruit Detection\Dataset"

IMG_SIZE = (224,224)
BATCH_SIZE = 32

# ==========================
# DATA GENERATOR
# ==========================

datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2,
    rotation_range=25,
    zoom_range=0.2,
    horizontal_flip=True
)

train_gen = datagen.flow_from_directory(
    DATASET,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    subset='training'
)

val_gen = datagen.flow_from_directory(
    DATASET,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    subset='validation'
)

# ==========================
# EXTRACT LABELS
# ==========================

class_names = list(train_gen.class_indices.keys())

# Split into fruit + quality
fruits = sorted(list(set([c.split("_")[0] for c in class_names])))

fruit_to_idx = {f:i for i,f in enumerate(fruits)}

# Save mapping
with open("fruit_map.json","w") as f:
    json.dump(fruit_to_idx,f)

# ==========================
# GENERATOR WRAPPER
# ==========================

def multi_output_generator(gen):

    while True:
        x, y = next(gen)

        fruit_labels = []
        quality_labels = []

        for i in range(len(y)):
            class_idx = np.argmax(y[i])
            class_name = class_names[class_idx]

            fruit = class_name.split("_")[0]
            quality = class_name.split("_")[1]

            fruit_labels.append(fruit_to_idx[fruit])
            quality_labels.append(0 if quality=="Fresh" else 1)

        yield x, {
            "fruit_output": tf.keras.utils.to_categorical(fruit_labels, len(fruits)),
            "quality_output": np.array(quality_labels)
        }

train_data = multi_output_generator(train_gen)
val_data = multi_output_generator(val_gen)

# ==========================
# MODEL (MobileNetV2)
# ==========================

base_model = MobileNetV2(
    input_shape=(224,224,3),
    include_top=False,
    weights='imagenet'
)

for layer in base_model.layers:
    layer.trainable = False

x = base_model.output
x = GlobalAveragePooling2D()(x)

# Fruit branch
fruit_output = Dense(len(fruits), activation='softmax', name='fruit_output')(x)

# Quality branch
quality_output = Dense(1, activation='sigmoid', name='quality_output')(x)

model = Model(inputs=base_model.input, outputs=[fruit_output, quality_output])

model.compile(
    optimizer='adam',
    loss={
        "fruit_output":"categorical_crossentropy",
        "quality_output":"binary_crossentropy"
    },
    metrics={
        "fruit_output":"accuracy",
        "quality_output":"accuracy"
    }
)

model.summary()

# ==========================
# TRAIN
# ==========================

model.fit(
    train_data,
    steps_per_epoch=100,
    validation_data=val_data,
    validation_steps=50,
    epochs=10
)

# ==========================
# SAVE MODEL
# ==========================

model.save("fruit_quality_combined.h5")

print("Model saved!")