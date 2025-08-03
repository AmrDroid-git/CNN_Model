import tkinter as tk
from PIL import Image, ImageGrab, ImageOps
import numpy as np
import tensorflow as tf
from scipy.ndimage import zoom

# Load the trained Kaggle model
model = tf.keras.models.load_model("mnist_cnn_model.h5", compile=False)
model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

class App(tk.Tk):
	def __init__(self):
		super().__init__()
		self.title("Draw a Digit")
		self.canvas = tk.Canvas(self, width=280, height=280, bg='white')
		self.canvas.pack()

		self.button_predict = tk.Button(self, text="Predict", command=self.predict_digit)
		self.button_predict.pack()

		self.label_result = tk.Label(self, text="Draw a number (0–9) then click Predict")
		self.label_result.pack()

		self.button_clear = tk.Button(self, text="Clear", command=self.clear_canvas)
		self.button_clear.pack()

		self.canvas.bind("<B1-Motion>", self.draw)

	def draw(self, event):
		x, y = event.x, event.y
		r = 4
		self.canvas.create_oval(x - r, y - r, x + r, y + r, fill='black')

	def clear_canvas(self):
		self.canvas.delete("all")
		self.label_result.config(text="Draw a number (0–9) then click Predict")

	def predict_digit(self):
		x = self.winfo_rootx() + self.canvas.winfo_x()
		y = self.winfo_rooty() + self.canvas.winfo_y()
		x1 = x + self.canvas.winfo_width()
		y1 = y + self.canvas.winfo_height()

		# Grab and process the image
		img = ImageGrab.grab().crop((x, y, x1, y1)).convert('L')
		img = ImageOps.invert(img)
		img = img.resize((28, 28), resample=Image.Resampling.LANCZOS)

		# Convert to numpy array
		img_array = np.array(img)
		img_array[img_array < 30] = 0

		coords = np.argwhere(img_array > 0)
		if coords.size == 0:
			self.label_result.config(text="Draw something!")
			return

		y_min, x_min = coords.min(axis=0)
		y_max, x_max = coords.max(axis=0)
		cropped = img_array[y_min:y_max+1, x_min:x_max+1]

		# Resize and pad
		scale = 20 / max(cropped.shape)
		cropped = zoom(cropped, (scale, scale), order=1)
		padded = np.zeros((28, 28))
		y_offset = (28 - cropped.shape[0]) // 2
		x_offset = (28 - cropped.shape[1]) // 2
		padded[y_offset:y_offset+cropped.shape[0], x_offset:x_offset+cropped.shape[1]] = cropped

		# Normalize and reshape for CNN
		padded = padded / 255.0
		img_input = padded.reshape(1, 28, 28, 1)

		# Predict
		prediction = model.predict(img_input)
		digit = np.argmax(prediction)
		self.label_result.config(text=f"Predicted Digit: {digit}")

# Run the app
if __name__ == "__main__":
	app = App()
	app.mainloop()
