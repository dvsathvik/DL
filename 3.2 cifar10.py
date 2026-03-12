import tensorflow as tf
import matplotlib.pyplot as plt
from tensorflow.keras import datasets, layers, models

# 1. Load and normalize data
(x_train, y_train), (x_test, y_test) = datasets.cifar10.load_data()
x_train = x_train.astype("float32") / 255.0
x_test  = x_test.astype("float32") / 255.0

# 2. Build CNN model
model = models.Sequential([
    layers.Conv2D(32,(3,3),activation='relu',input_shape=(32,32,3)),
    layers.MaxPooling2D((2,2)),
    layers.Conv2D(64,(3,3),activation='relu'),
    layers.MaxPooling2D((2,2)),
    layers.Flatten(),
    layers.Dense(64,activation='relu'),
    layers.Dense(10,activation='softmax')
])

# 3. Compile model
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# 4. Train model
history = model.fit(
    x_train, y_train,
    epochs=10,
    validation_data=(x_test,y_test)
)

# 5. Plot accuracy graph
plt.plot(history.history['accuracy'],label='train_acc')
plt.plot(history.history['val_accuracy'],label='val_acc')
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.show()

# 6. Evaluate model
test_loss, test_acc = model.evaluate(x_test,y_test)
print("Test Accuracy:", test_acc)

# 7. Test a single image
index = 5
plt.imshow(x_test[index])
plt.title("Test Image")
plt.axis("off")
plt.show()

pred = model.predict(x_test[index:index+1])
print("Predicted class:", pred.argmax())
print("Actual class:", y_test[index][0])
