import pandas as pd
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

# Load test.csv (no labels!)
test_df = pd.read_csv("test.csv")
X_test = test_df.values / 255.0
X_test = X_test.reshape(-1, 28, 28, 1)

# Load trained model
model = tf.keras.models.load_model("mnist_cnn_model.h5", compile=False)
model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

# Predict first 5 images
predictions = model.predict(X_test[:5])

for i in range(5):
	plt.imshow(X_test[i].reshape(28, 28), cmap='gray')
	plt.title(f"Predicted: {np.argmax(predictions[i])}")
	plt.axis("off")
	plt.show()
