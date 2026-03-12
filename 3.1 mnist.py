# ------------------------
# 1) Imports
# ------------------------
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns

print("TF version:", tf.__version__)

# ------------------------
# 2) Load Data
# ------------------------
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

# ------------------------
# 3) Dataset Inspection
# ------------------------
plt.figure(figsize=(6,3))
sns.countplot(x=y_train)
plt.title("MNIST Train Label Counts")
plt.show()

print("NaN in x_train?", np.isnan(x_train).any())
print("NaN in x_test ?", np.isnan(x_test).any())

# ------------------------
# 4) Data Preprocessing
# ------------------------
x_train = (x_train.astype("float32") / 255.0)[..., None]
x_test = (x_test.astype("float32") / 255.0)[..., None]

num_classes = 10
y_train = tf.one_hot(y_train.astype(np.int32), depth=num_classes)
y_test = tf.one_hot(y_test.astype(np.int32), depth=num_classes)

# ------------------------
# 5) Visualize Sample Image
# ------------------------
idx = 100
plt.imshow(x_train[idx, :, :, 0], cmap="gray")
plt.title(f"Example image (idx={idx})")
plt.axis("off")
plt.show()

print("One-hot label:", y_train[idx].numpy())

# ------------------------
# 6) Model Parameters
# ------------------------
batch_size = 64
epochs = 5
input_shape = (28, 28, 1)

# ------------------------
# 7) Model Architecture
# ------------------------
model = tf.keras.Sequential([
    tf.keras.layers.Conv2D(32, (5,5), padding="same", activation="relu", input_shape=input_shape),
    tf.keras.layers.Conv2D(32, (5,5), padding="same", activation="relu"),
    tf.keras.layers.MaxPool2D(),
    tf.keras.layers.Dropout(0.25),

    tf.keras.layers.Conv2D(64, (3,3), padding="same", activation="relu"),
    tf.keras.layers.Conv2D(64, (3,3), padding="same", activation="relu"),
    tf.keras.layers.MaxPool2D(strides=(2,2)),
    tf.keras.layers.Dropout(0.25),

    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(128, activation="relu"),
    tf.keras.layers.Dropout(0.5),
    tf.keras.layers.Dense(num_classes, activation="softmax")
])

# ------------------------
# 8) Compile Model
# ------------------------
model.compile(
    optimizer=tf.keras.optimizers.RMSprop(epsilon=1e-8),
    loss="categorical_crossentropy",
    metrics=["acc"]
)

# ------------------------
# 9) Early Stopping Callback
# ------------------------
class StopAt995(tf.keras.callbacks.Callback):
    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        if logs.get("acc", 0) > 0.995:
            print("\nReached 99.5% training accuracy — stopping!")
            self.model.stop_training = True

# ------------------------
# 10) Train Model
# ------------------------
history = model.fit(
    x_train,
    y_train,
    batch_size=batch_size,
    epochs=epochs,
    validation_split=0.1,
    callbacks=[StopAt995()],
    verbose=1
)

# ------------------------
# 11) Training Curves
# ------------------------
plt.figure(figsize=(12,4))

plt.subplot(1,2,1)
plt.plot(history.history["loss"], label="train_loss")
plt.plot(history.history["val_loss"], label="val_loss")
plt.title("Loss")
plt.legend()

plt.subplot(1,2,2)
plt.plot(history.history["acc"], label="train_acc")
plt.plot(history.history["val_acc"], label="val_acc")
plt.title("Accuracy")
plt.legend()

plt.show()

# ------------------------
# 12) Test Evaluation
# ------------------------
test_loss, test_acc = model.evaluate(x_test, y_test, verbose=1)
print(f"Test Loss: {test_loss:.4f} | Test Acc: {test_acc:.4f}")

# ------------------------
# 13) Confusion Matrix
# ------------------------
y_pred = model.predict(x_test, verbose=0)

y_pred_cls = np.argmax(y_pred, axis=1)
y_true_cls = np.argmax(y_test.numpy(), axis=1)

cm = tf.math.confusion_matrix(y_true_cls, y_pred_cls).numpy()

plt.figure(figsize=(10,8))
sns.heatmap(cm, annot=True, fmt="g")
plt.title("Confusion Matrix (MNIST)")
plt.xlabel("Predicted")
plt.ylabel("True")
plt.show()