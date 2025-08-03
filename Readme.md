# 🧠 CNN Model for Handwritten Digit Recognition

This project implements a Convolutional Neural Network (CNN) to recognize handwritten digits using the MNIST dataset and Kaggle-formatted data. It supports training, testing, image prediction, and CSV submission generation.

## 📁 Project Structure

```
CNN MODEL/
│
├── kaggle training model/
│   ├── digit_model.h5                # Trained model from Kaggle dataset
│   ├── draw_and_predict.py           # Draw a digit and predict it using the model
│   ├── number_perdict.py             # Predict a digit from an image file
│   ├── number.jpg                    # Sample input image for prediction
│   ├── predict_from_test_csv.py     # Predict on Kaggle test set and output CSV
│   ├── sample_submission.csv        # Sample submission format for Kaggle
│   ├── test.csv                     # Kaggle test data
│   ├── train_from_kaggle.py         # Script to train model from Kaggle data
│   ├── train.csv                    # Kaggle training data
│
├── test_cnn/
│   ├── mnist_cnn_model.h5           # Another model trained on classic MNIST
│   ├── number_predict.py            # Prediction script for test_cnn setup
```

## 🚀 How to Use

### 1. 🧠 Train the Model (Kaggle Format)

```bash
python train_from_kaggle.py
```

Train a CNN model using `train.csv` and save it as `digit_model.h5`.

---

### 2. 🔍 Predict from an Image

```bash
python number_perdict.py
```

Load `number.jpg`, preprocess it, and predict the digit.

---

### 3. 🧑‍🎨 Draw & Predict

```bash
python draw_and_predict.py
```

Open a canvas to draw a digit and get a live prediction.

---

### 4. 📤 Predict on Kaggle Test Set

```bash
python predict_from_test_csv.py
```

Generate `submission.csv` for Kaggle based on `test.csv`.

---

## 📦 Requirements

- Python 3.x
- TensorFlow / Keras
- NumPy
- OpenCV
- Matplotlib

Install dependencies:

```bash
pip install -r requirements.txt
```

## 📝 Notes

- Models are saved in `.h5` format.
- Ideal for digit recognition demos, MNIST practice, and Kaggle competitions.

## 👨‍💻 Author

Created by **AmrDroid**  
INSAT Student
