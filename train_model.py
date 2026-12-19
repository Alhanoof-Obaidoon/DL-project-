
# Import libraries

import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

from tensorflow.keras import layers, models
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.metrics import classification_report


# Dataset settings

img_height = 180
img_width = 180
batch_size = 32
epochs = 15

tf.keras.utils.set_random_seed(123)

class_names = [
    "daisy",
    "dandelion",
    "roses",
    "sunflowers",
    "tulips"
]


# Download the dataset

dataset_url = "https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz"

downloaded_path = tf.keras.utils.get_file(
    fname="flower_photos",
    origin=dataset_url,
    untar=True
)

downloaded_path = Path(downloaded_path)


# Find the correct dataset folder

data_dir = None

for folder in downloaded_path.parent.rglob("daisy"):

    if folder.is_dir():

        candidate = folder.parent

        if all(
            any((candidate / name).glob("*.jpg"))
            for name in class_names
        ):
            data_dir = candidate
            break

if data_dir is None:
    raise FileNotFoundError("Flower dataset not found")


# Load the dataset

image_paths = []
labels = []

for i, name in enumerate(class_names):

    for file in sorted((data_dir / name).glob("*.jpg")):

        image_paths.append(str(file))
        labels.append(i)


# Explore the dataset

print("Dataset location:", data_dir)
print("Total images:", len(image_paths))
print("Number of classes:", len(class_names))
print("Flower categories:", class_names)

for i, name in enumerate(class_names):
    print(name, ":", labels.count(i))


# Visualize the dataset distribution

plt.bar(class_names, np.bincount(labels), color="pink")
plt.xlabel("Flower Categories")
plt.ylabel("Number of Images")
plt.title("Flower Dataset Distribution")
plt.show()


# Split the dataset

# 70% training and 30% remaining

train_paths, temp_paths, train_labels, temp_labels = train_test_split(
    image_paths,
    labels,
    test_size=0.30,
    random_state=123,
    stratify=labels
)

# 15% validation and 15% testing

val_paths, test_paths, val_labels, test_labels = train_test_split(
    temp_paths,
    temp_labels,
    test_size=0.50,
    random_state=123,
    stratify=temp_labels
)

print("Training images:", len(train_paths))
print("Validation images:", len(val_paths))
print("Testing images:", len(test_paths))


# Preprocess the images

def load_image(path, label):

    image = tf.io.read_file(path)

    image = tf.io.decode_jpeg(image, channels=3)

    image = tf.image.resize(
        image, (img_height, img_width)
    )

    return image, label


# Create datasets

def create_dataset(paths, labels, training=False):

    dataset = tf.data.Dataset.from_tensor_slices(
        (paths, labels)
    )

    if training:
        dataset = dataset.shuffle(len(paths), seed=123)

    dataset = dataset.map(load_image)

    dataset = dataset.batch(batch_size)

    return dataset


train_ds = create_dataset(train_paths, train_labels, True)

val_ds = create_dataset(val_paths, val_labels)

test_ds = create_dataset(test_paths, test_labels)


# Visualize sample images

plt.figure(figsize=(8, 8))

for images, image_labels in train_ds.take(1):

    for i in range(9):

        plt.subplot(3, 3, i + 1)

        plt.imshow(images[i].numpy().astype("uint8"))

        plt.title(class_names[int(image_labels[i])])

        plt.axis("off")

plt.tight_layout()
plt.show()


# Build the CNN model

model = models.Sequential()

# Input layer

model.add(layers.Input(shape=(180, 180, 3)))

# Normalization

model.add(layers.Rescaling(1./255))

# First convolutional layer

model.add(layers.Conv2D(
    32, (3, 3),
    activation="relu",
    padding="same"
))

model.add(layers.MaxPooling2D((2, 2)))

# Second convolutional layer

model.add(layers.Conv2D(
    64, (3, 3),
    activation="relu",
    padding="same"
))

model.add(layers.MaxPooling2D((2, 2)))

# Third convolutional layer

model.add(layers.Conv2D(
    128, (3, 3),
    activation="relu",
    padding="same"
))

model.add(layers.MaxPooling2D((2, 2)))

# Flatten layer

model.add(layers.Flatten())

# Hidden layer

model.add(layers.Dense(128, activation="relu"))

# Dropout layer

model.add(layers.Dropout(0.5))

# Output layer

model.add(layers.Dense(5, activation="softmax"))


# Compile the model

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)


# Display model architecture

model.summary()


# Train the model

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=epochs
)


# Evaluate the model

test_loss, test_accuracy = model.evaluate(test_ds)

print("Testing Accuracy:", test_accuracy * 100, "%")
print("Testing Loss:", test_loss)


# Save the trained model

model_path = Path(__file__).resolve().parent / "flower_model.keras"

model.save(str(model_path))

print("Model saved successfully!")


# Training and validation accuracy graph

plt.figure()

plt.plot(
    range(1, epochs + 1),
    history.history["accuracy"],
    label="Training Accuracy"
)

plt.plot(
    range(1, epochs + 1),
    history.history["val_accuracy"],
    label="Validation Accuracy"
)

plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Training and Validation Accuracy")
plt.legend()
plt.show()


# Training and validation loss graph

plt.figure()

plt.plot(
    range(1, epochs + 1),
    history.history["loss"],
    label="Training Loss"
)

plt.plot(
    range(1, epochs + 1),
    history.history["val_loss"],
    label="Validation Loss"
)

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training and Validation Loss")
plt.legend()
plt.show()


# Get actual and predicted labels

y_true = []
y_pred = []

for images, image_labels in test_ds:

    predictions = model.predict(images, verbose=0)

    predicted_labels = np.argmax(predictions, axis=1)

    y_true.extend(image_labels.numpy())

    y_pred.extend(predicted_labels)


# Confusion matrix

cm = confusion_matrix(y_true, y_pred)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=class_names
)

display.plot(cmap="Blues")

plt.title("CNN Confusion Matrix")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()


# Classification report

print("Classification Report:")

print(classification_report(
    y_true,
    y_pred,
    target_names=class_names,
    zero_division=0
))
