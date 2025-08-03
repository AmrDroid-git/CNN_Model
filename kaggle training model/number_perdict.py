import cv2
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

def preprocess_image(image_path):
    # Read image in grayscale
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    
    # Invert colors (MNIST has white digits on black background)
    img = cv2.bitwise_not(img)
    
    # Resize to 28x28 (MNIST input size)
    img = cv2.resize(img, (28, 28))
    
    # Normalize and reshape for model input
    img = img.astype('float32') / 255.0
    img = img.reshape(1, 28, 28, 1)  # Add batch and channel dimensions
    
    return img

# Load your trained model
model = tf.keras.models.load_model("digit_model.h5", compile=False)
model.compile(optimizer='adam', 
              loss='sparse_categorical_crossentropy', 
              metrics=['accuracy'])

# Path to your image
image_path = "number.png"  # Change this to your image path

# Preprocess and predict
processed_img = preprocess_image(image_path)
prediction = model.predict(processed_img)
predicted_digit = np.argmax(prediction)
confidence = np.max(prediction)

# Display results
plt.imshow(processed_img[0, :, :, 0], cmap='gray')
plt.title(f"Predicted: {predicted_digit} (Confidence: {confidence:.2f})")
plt.axis("off")
plt.show()

print(f"\nPredicted Digit: {predicted_digit}")
print(f"Confidence: {confidence*100:.2f}%")