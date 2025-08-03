import os
import cv2
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

# Folder containing images
image_folder = "test_cnn"

# Load model
model = tf.keras.models.load_model("mnist_cnn_model.h5", compile=False)
model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

def preprocess_image(image_path):
	# Original for display
	original = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
	
	# Preprocess for prediction
	img = cv2.bitwise_not(original)
	img = cv2.resize(img, (28, 28))
	img = img.astype('float32') / 255.0
	return original, img.reshape(1, 28, 28, 1), img

# Loop through images
for filename in os.listdir(image_folder):
	if filename.lower().endswith((".png", ".jpg", ".jpeg")):
		image_path = os.path.join(image_folder, filename)

		original_img, img_input, preprocessed_img = preprocess_image(image_path)

		# Predict
		prediction = model.predict(img_input)
		predicted_digit = np.argmax(prediction)
		confidence = np.max(prediction)

		# Show both images
		plt.figure(figsize=(6, 3))

		plt.subplot(1, 2, 1)
		plt.imshow(original_img, cmap='gray')
		plt.title("Original Image")
		plt.axis("off")

		plt.subplot(1, 2, 2)
		plt.imshow(preprocessed_img, cmap='gray')
		plt.title("Preprocessed (28x28)")
		plt.axis("off")

		plt.suptitle(f"{filename} → Predicted: {predicted_digit} (Confidence: {confidence*100:.2f}%)")
		plt.tight_layout()
		plt.show()

		print(f"{filename} → Predicted: {predicted_digit} (Confidence: {confidence*100:.2f}%)\n")
