import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf

from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Input, Conv2D, MaxPooling2D, Dropout, Flatten, Dense
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint

from sklearn.metrics import classification_report, confusion_matrix

DATASET_PATH = "Images/rps-cv-images"

MODEL_PATH = "Models/model_jurnal_terbaik.keras"
LAST_MODEL_PATH = "Models/model_jurnal_epoch_terakhir.keras"

OUTPUT_PATH = "outputs"

IMAGE_HEIGHT = 100
IMAGE_WIDTH = 150
BATCH_SIZE = 32
EPOCHS = 100
LEARNING_RATE = 0.001
SEED = 42

os.makedirs("Models", exist_ok=True)
os.makedirs(OUTPUT_PATH, exist_ok=True)

# cek dataset
print("Cek folder dataset:")

if not os.path.exists(DATASET_PATH):
    raise FileNotFoundError(
        f"Folder dataset tidak ditemukan: {DATASET_PATH}"
    )

print(os.listdir(DATASET_PATH))

for class_name in os.listdir(DATASET_PATH):
    class_path = os.path.join(DATASET_PATH, class_name)

    if os.path.isdir(class_path):
        total_images = len(os.listdir(class_path))
        print(f"{class_name}: {total_images} gambar")


# preprocessing
datagen = ImageDataGenerator(
    rescale=1.0 / 255.0,
    validation_split=0.2
)

train_generator = datagen.flow_from_directory(
    DATASET_PATH,
    target_size=(IMAGE_HEIGHT, IMAGE_WIDTH),
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    subset="training",
    shuffle=True,
    seed=SEED
)

validation_generator = datagen.flow_from_directory(
    DATASET_PATH,
    target_size=(IMAGE_HEIGHT, IMAGE_WIDTH),
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    subset="validation",
    shuffle=False,
    seed=SEED
)

print("\nUrutan kelas:")
print(train_generator.class_indices)


# model cnn
model = Sequential([
    Input(shape=(IMAGE_HEIGHT, IMAGE_WIDTH, 3)),

    Conv2D(
        filters=16,
        kernel_size=(3, 3),
        activation="relu"
    ),
    MaxPooling2D(pool_size=(2, 2)),
    Dropout(0.2),

    Conv2D(
        filters=16,
        kernel_size=(3, 3),
        activation="relu"
    ),
    MaxPooling2D(pool_size=(2, 2)),
    Dropout(0.2),

    Conv2D(
        filters=32,
        kernel_size=(3, 3),
        activation="relu"
    ),
    MaxPooling2D(pool_size=(2, 2)),
    Dropout(0.2),

    Flatten(),

    Dense(64, activation="relu"),
    Dropout(0.2),

    Dense(3, activation="softmax")
])

model.summary()


# compile model
optimizer = Adam(learning_rate=LEARNING_RATE)

model.compile(
    optimizer=optimizer,
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

# callback
checkpoint = ModelCheckpoint(
    filepath=MODEL_PATH,
    monitor="val_accuracy",
    save_best_only=True,
    mode="max",
    verbose=1
)


# train model
history = model.fit(
    train_generator,
    validation_data=validation_generator,
    epochs=EPOCHS,
    callbacks=[checkpoint]
)


# simpan model epoch terakhir
model.save(LAST_MODEL_PATH)

print(f"\nModel epoch terakhir disimpan ke: {LAST_MODEL_PATH}")
print(f"Model terbaik disimpan ke: {MODEL_PATH}")

# grafik akurasi
plt.figure()
plt.plot(history.history["accuracy"], label="Training Accuracy")
plt.plot(history.history["val_accuracy"], label="Validation Accuracy")
plt.title("Accuracy Plot")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.savefig(os.path.join(OUTPUT_PATH, "accuracy_plot.png"))
plt.close()


# grafik loss
plt.figure()
plt.plot(history.history["loss"], label="Training Loss")
plt.plot(history.history["val_loss"], label="Validation Loss")
plt.title("Loss Plot")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.savefig(os.path.join(OUTPUT_PATH, "loss_plot.png"))
plt.close()


# informasi model terbaik
best_epoch = np.argmax(history.history["val_accuracy"]) + 1
best_val_accuracy = np.max(history.history["val_accuracy"])
best_val_loss = history.history["val_loss"][best_epoch - 1]

print("\nInformasi model terbaik:")
print(f"Epoch terbaik      : {best_epoch}")
print(f"Best val_accuracy  : {best_val_accuracy:.4f}")
print(f"Best val_loss      : {best_val_loss:.4f}")

# evaluasi model terbaik
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"Model terbaik tidak ditemukan di: {MODEL_PATH}\n"
        "Pastikan callbacks=[checkpoint] sudah dimasukkan ke dalam model.fit()."
    )

model = load_model(MODEL_PATH)

print(f"\nModel terbaik berhasil dimuat dari: {MODEL_PATH}")

validation_generator.reset()

prediction_probabilities = model.predict(validation_generator)

y_pred = np.argmax(prediction_probabilities, axis=1)
y_true = validation_generator.classes

class_names = list(validation_generator.class_indices.keys())

# classification report
report = classification_report(
    y_true,
    y_pred,
    target_names=class_names,
    output_dict=True
)

report_df = pd.DataFrame(report).transpose()
report_df.to_csv(os.path.join(OUTPUT_PATH, "classification_report.csv"))

print("\nClassification Report:")
print(classification_report(y_true, y_pred, target_names=class_names))


# confusion matrix
cm = confusion_matrix(y_true, y_pred)

cm_df = pd.DataFrame(
    cm,
    index=[f"Actual {name}" for name in class_names],
    columns=[f"Predicted {name}" for name in class_names]
)

cm_df.to_csv(os.path.join(OUTPUT_PATH, "confusion_matrix.csv"))

plt.figure()
plt.imshow(cm)
plt.title("Confusion Matrix")
plt.xlabel("Predicted Class")
plt.ylabel("True Class")
plt.xticks(np.arange(len(class_names)), class_names)
plt.yticks(np.arange(len(class_names)), class_names)

for i in range(len(class_names)):
    for j in range(len(class_names)):
        plt.text(j, i, cm[i, j], ha="center", va="center")

plt.colorbar()
plt.savefig(os.path.join(OUTPUT_PATH, "confusion_matrix.png"))
plt.close()


print("\nConfusion matrix berhasil disimpan.")
print("Classification report berhasil disimpan.")
print("Evaluasi selesai.")