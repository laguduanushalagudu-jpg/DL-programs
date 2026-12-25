import numpy as np 
import matplotlib.pyplot as plt 
import tensorflow as tf 
from sklearn.datasets import load_digits 
from sklearn.model_selection import train_test_split 
from sklearn.metrics import confusion_matrix 
from sklearn.metrics import classification_report 
# Set random seeds for reproducibility 
np.random.seed(42) 
tf.random.set_seed(42) 
# STEP 2: LOAD THE DIGITS DATASET 
digits = load_digits() 
X = digits.data 
y = digits.target 
print("Dataset Shape:", X.shape) 
print("Target Shape:", y.shape) 
print("Image Dimensions:", digits.images.shape) 
print("Unique Labels:", np.unique(y)) 
# STEP 3: VISUALIZE SAMPLE DIGIT IMAGES 
plt.figure(figsize=(8, 8)) 
for i in range(25): 
    plt.subplot(5, 5, i + 1) 
    plt.imshow(digits.images[i], cmap='gray') 
    plt.title("Label: " + str(y[i])) 
    plt.axis('off') 
plt.tight_layout() 
#plt.show() 
# STEP 4: NORMALIZE THE INPUT DATA 
# Pixel values range from 0 to 16 
X = X / 16.0 
# STEP 5: SPLIT DATASET INTO TRAINING AND 
# VALIDATION DATA (80:20) 
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y) 
print("Training Samples:", X_train.shape[0]) 
print("Validation Samples:", X_val.shape[0]) 
# STEP 6: BUILD THE MLP MODEL 
model = tf.keras.Sequential([tf.keras.layers.Input(shape=(64,)),  
tf.keras.layers.Dense(128, activation='relu' ), 
    tf.keras.layers.Dense(64, activation='relu'), 
tf.keras.layers.Dense(10, activation='softmax')]) 
# Display model architecture 
model.summary() 
# STEP 7: COMPILE THE MODEL 
model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy']) 
# STEP 8: TRAIN THE MODEL USING BACKPROPAGATION 
history = model.fit(X_train, y_train, epochs=50, batch_size=32, validation_data=(X_val, y_val), 
verbose=1) 
# STEP 9: PLOT TRAINING AND VALIDATION 
# ACCURACY CURVES 
plt.figure(figsize=(10, 5)) 
plt.plot(history.history['accuracy'], label='Training Accuracy') 
plt.plot(history.history['val_accuracy'], label='Validation Accuracy') 
plt.title('Training and Validation Accuracy') 
plt.xlabel('Epochs') 
plt.ylabel('Accuracy') 
plt.legend() 
plt.grid(True) 
plt.show() 
# STEP 10: PLOT TRAINING AND VALIDATION LOSS 
plt.figure(figsize=(10, 5)) 
plt.plot(history.history['loss'], label='Training Loss') 
plt.plot(history.history['val_loss'], label='Validation Loss') 
plt.title('Training and Validation Loss') 
plt.xlabel('Epochs') 
plt.ylabel('Loss') 
plt.legend() 
plt.grid(True) 
plt.show() 
# STEP 11: EVALUATE THE MODEL 
val_loss, val_accuracy = model.evaluate(X_val, y_val, verbose=0) 
print("Validation Loss:", val_loss) 
print("Validation Accuracy:", val_accuracy) 
# STEP 12: GENERATE PREDICTIONS 
y_pred_prob = model.predict(X_val) 
y_pred = np.argmax(y_pred_prob, axis=1) 
# STEP 13: CONFUSION MATRIX 
cm = confusion_matrix(y_val, y_pred) 
plt.figure(figsize=(9, 7)) 
plt.imshow(cm, cmap='Blues') 
plt.title('Confusion Matrix') 
plt.xlabel('Predicted Label') 
plt.ylabel('Actual Label') 
plt.xticks(np.arange(10)) 
plt.yticks(np.arange(10)) 
for i in range(10): 
    for j in range(10): 
        plt.text(j, i, cm[i, j], ha='center', va='center', color='black') 
plt.colorbar() 
plt.tight_layout() 
plt.show() 
# STEP 14: CLASSIFICATION REPORT 
print("Classification Report:") 
print(classification_report(y_val, y_pred, digits=4)) 
