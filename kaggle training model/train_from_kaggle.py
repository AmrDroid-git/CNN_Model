import pandas as pd
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split

# Load train.csv
df = pd.read_csv("train.csv")
X = df.drop("label", axis=1).values
y = df["label"].values

# Normalize and reshape for CNN
X = X / 255.0
X = X.reshape(-1, 28, 28, 1)

# Split for validation
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.1)

# Define CNN model
model = tf.keras.Sequential([
	tf.keras.layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
	tf.keras.layers.MaxPooling2D((2, 2)),
	tf.keras.layers.Conv2D(64, (3, 3), activation='relu'),
	tf.keras.layers.MaxPooling2D((2, 2)),
	tf.keras.layers.Flatten(),
	tf.keras.layers.Dense(128, activation='relu'),
	tf.keras.layers.Dense(10, activation='softmax')
])

# Compile and train
model.compile(optimizer='adam',
			  loss='sparse_categorical_crossentropy',
			  metrics=['accuracy'])

model.fit(X_train, y_train, epochs=10, validation_data=(X_val, y_val))

# Save model
model.save("digit_model.h5")
