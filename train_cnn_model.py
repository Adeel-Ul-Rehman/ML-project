"""
========================================================
URDU OCR - CNN TRAINING
========================================================
"""

# ======================================================
# IMPORTS
# ======================================================

import numpy as np
import tensorflow as tf

from tensorflow.keras.models import Sequential

from tensorflow.keras.layers import (
    Conv2D,
    MaxPooling2D,
    Dense,
    Dropout,
    Flatten,
    BatchNormalization
)

from tensorflow.keras.callbacks import (
    EarlyStopping,
    ReduceLROnPlateau,
    ModelCheckpoint
)

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    confusion_matrix,
    classification_report
)

# ======================================================
# LOAD DATASET
# ======================================================

print("\n================================================")
print("LOADING DATASET")
print("================================================")

X_train = np.load("X_train.npy")
X_val   = np.load("X_val.npy")
X_test  = np.load("X_test.npy")

y_train = np.load("y_train.npy")
y_val   = np.load("y_val.npy")
y_test  = np.load("y_test.npy")

# ======================================================
# DATASET INFO
# ======================================================

print("\n================================================")
print("DATASET INFO")
print("================================================")

print("X_train:", X_train.shape)
print("X_val  :", X_val.shape)
print("X_test :", X_test.shape)

print("y_train:", y_train.shape)
print("y_val  :", y_val.shape)
print("y_test :", y_test.shape)

# ======================================================
# NUMBER OF CLASSES
# ======================================================

NUM_CLASSES = len(np.unique(y_train))

print("\n================================================")
print("NUMBER OF CLASSES")
print("================================================")

print("Classes:", NUM_CLASSES)

# ======================================================
# BUILD CNN MODEL
# ======================================================

print("\n================================================")
print("BUILDING CNN MODEL")
print("================================================")

model = Sequential([

    # --------------------------------------------------
    # BLOCK 1
    # --------------------------------------------------

    Conv2D(
        32,
        (3, 3),
        activation='relu',
        padding='same',
        input_shape=(128, 128, 1)
    ),

    BatchNormalization(),

    MaxPooling2D((2, 2)),

    # --------------------------------------------------
    # BLOCK 2
    # --------------------------------------------------

    Conv2D(
        64,
        (3, 3),
        activation='relu',
        padding='same'
    ),

    BatchNormalization(),

    MaxPooling2D((2, 2)),

    # --------------------------------------------------
    # BLOCK 3
    # --------------------------------------------------

    Conv2D(
        128,
        (3, 3),
        activation='relu',
        padding='same'
    ),

    BatchNormalization(),

    MaxPooling2D((2, 2)),

    # --------------------------------------------------
    # BLOCK 4
    # --------------------------------------------------

    Conv2D(
        256,
        (3, 3),
        activation='relu',
        padding='same'
    ),

    BatchNormalization(),

    MaxPooling2D((2, 2)),

    # --------------------------------------------------
    # FLATTEN
    # --------------------------------------------------

    Flatten(),

    # --------------------------------------------------
    # DENSE LAYERS
    # --------------------------------------------------

    Dense(512, activation='relu'),

    Dropout(0.5),

    Dense(256, activation='relu'),

    Dropout(0.3),

    # --------------------------------------------------
    # OUTPUT
    # --------------------------------------------------

    Dense(NUM_CLASSES, activation='softmax')

])

# ======================================================
# COMPILE MODEL
# ======================================================

model.compile(

    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.001
    ),

    loss='sparse_categorical_crossentropy',

    metrics=['accuracy']
)

# ======================================================
# MODEL SUMMARY
# ======================================================

print("\n================================================")
print("MODEL SUMMARY")
print("================================================")

model.summary()

# ======================================================
# CALLBACKS
# ======================================================

early_stopping = EarlyStopping(
    monitor='val_loss',
    patience=8,
    restore_best_weights=True
)

reduce_lr = ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.5,
    patience=3,
    verbose=1
)

checkpoint = ModelCheckpoint(
    "best_cnn_model.keras",
    monitor='val_accuracy',
    save_best_only=True,
    verbose=1
)

# ======================================================
# TRAIN MODEL
# ======================================================

print("\n================================================")
print("TRAINING STARTED")
print("================================================")

history = model.fit(

    X_train,
    y_train,

    validation_data=(X_val, y_val),

    epochs=40,

    batch_size=32,

    callbacks=[
        early_stopping,
        reduce_lr,
        checkpoint
    ],

    verbose=1
)

# ======================================================
# EVALUATE MODEL
# ======================================================

print("\n================================================")
print("TEST EVALUATION")
print("================================================")

test_loss, test_accuracy = model.evaluate(
    X_test,
    y_test,
    verbose=0
)

print(f"Test Loss     : {test_loss:.4f}")
print(f"Test Accuracy : {test_accuracy:.4f}")

# ======================================================
# ACCURACY GRAPH
# ======================================================

plt.figure(figsize=(8, 5))

plt.plot(history.history['accuracy'])
plt.plot(history.history['val_accuracy'])

plt.title('Model Accuracy')

plt.xlabel('Epoch')
plt.ylabel('Accuracy')

plt.legend(['Train', 'Validation'])

plt.grid(True)

plt.show()

# ======================================================
# LOSS GRAPH
# ======================================================

plt.figure(figsize=(8, 5))

plt.plot(history.history['loss'])
plt.plot(history.history['val_loss'])

plt.title('Model Loss')

plt.xlabel('Epoch')
plt.ylabel('Loss')

plt.legend(['Train', 'Validation'])

plt.grid(True)

plt.show()

# ======================================================
# PREDICTIONS
# ======================================================

print("\n================================================")
print("GENERATING PREDICTIONS")
print("================================================")

y_pred_probs = model.predict(X_test)

y_pred = np.argmax(y_pred_probs, axis=1)

# ======================================================
# CONFUSION MATRIX
# ======================================================

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(14, 12))

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues'
)

plt.title("Confusion Matrix")

plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.show()

# ======================================================
# CLASSIFICATION REPORT
# ======================================================

print("\n================================================")
print("CLASSIFICATION REPORT")
print("================================================")

print(
    classification_report(
        y_test,
        y_pred
    )
)

# ======================================================
# SAVE FINAL MODEL
# ======================================================

model.save("final_cnn_model.keras")

print("\n================================================")
print("TRAINING COMPLETE")
print("================================================")

print("Best Model Saved  : best_cnn_model.keras")
print("Final Model Saved : final_cnn_model.keras")

print("================================================")