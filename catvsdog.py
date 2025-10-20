# Step 1: Import necessary libraries
import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.preprocessing import image
from tensorflow.keras.optimizers import RMSprop

# Step 2: Define dataset paths
BASE_DIR = r"C:/Users/Dell/Downloads/cat vs dog/dataset"
TRAINING_DIR = os.path.join(BASE_DIR, "training_set")
TESTING_DIR = os.path.join(BASE_DIR, "test_set")

# Step 3: Preprocess the data using ImageDataGenerator
train_datagen = ImageDataGenerator(rescale=1.0/255.)
test_datagen = ImageDataGenerator(rescale=1.0/255.)

train_generator = train_datagen.flow_from_directory(
    TRAINING_DIR,
    batch_size=32,
    class_mode='binary',
    target_size=(150, 150)
)

validation_generator = test_datagen.flow_from_directory(
    TESTING_DIR,
    batch_size=32,
    class_mode='binary',
    target_size=(150, 150)
)

# Step 4: Define the CNN model
model = tf.keras.models.Sequential([
    tf.keras.layers.Conv2D(32, (3, 3), activation='relu', input_shape=(150, 150, 3)),
    tf.keras.layers.MaxPooling2D(2, 2),
    tf.keras.layers.Conv2D(64, (3, 3), activation='relu'),
    tf.keras.layers.MaxPooling2D(2, 2),
    tf.keras.layers.Conv2D(128, (3, 3), activation='relu'),
    tf.keras.layers.MaxPooling2D(2, 2),
    tf.keras.layers.Dropout(0.5),  # helps reduce overfitting
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(512, activation='relu'),
    tf.keras.layers.Dense(1, activation='sigmoid')
])

# Step 5: Compile the model
model.compile(
    loss='binary_crossentropy',
    optimizer=RMSprop(learning_rate=0.0003),
    metrics=['accuracy']
)

# Step 6: Train the model
history = model.fit(
    train_generator,
    epochs=10,
    validation_data=validation_generator,
    verbose=1
)

# Step 7: Prediction on a new image (placed before plotting for VS Code visibility)
img_path = os.path.join(BASE_DIR, "single_prediction", "cat_or_dog_2.jpg")

if os.path.exists(img_path):
    img = image.load_img(img_path, target_size=(150, 150))
    x = image.img_to_array(img)
    x = np.expand_dims(x, axis=0)
    x = x / 255.0

    prediction = model.predict(x)[0][0]
    print("\nPrediction Score:", prediction)

    if prediction > 0.5:
        result = "It's a dog 🐶"
    else:
        result = "It's a cat 🐱"

    print("Prediction Result:", result)

    # Optional: Show the image with prediction title
    plt.imshow(img)
    plt.title(result)
    plt.axis('off')
    plt.show()
else:
    print("❌ Image not found at path:", img_path)

# Step 8: Plot training results
acc = history.history['accuracy']
val_acc = history.history['val_accuracy']
loss = history.history['loss']
val_loss = history.history['val_loss']
epochs = range(len(acc))

plt.plot(epochs, acc, 'r', label='Training Accuracy')
plt.plot(epochs, val_acc, 'b', label='Validation Accuracy')
plt.title('Training vs Validation Accuracy')
plt.legend()
plt.figure()

plt.plot(epochs, loss, 'r', label='Training Loss')
plt.plot(epochs, val_loss, 'b', label='Validation Loss')
plt.title('Training vs Validation Loss')
plt.legend()
plt.show()

# Step 9: Safely exit (optional, especially for VS Code)
plt.close('all')
sys.exit(0)