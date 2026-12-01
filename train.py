import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.applications.vgg16 import preprocess_input
from imblearn.over_sampling import SMOTE

DATA_PATH = "Dataset"
# These are your top-level category names
categories = ['BIRAD1', 'BIRAD3', 'BIRAD4', 'BIRAD5']

def load_and_extract():
    # Load ResNet50 for feature extraction
    resnet = ResNet50(weights='imagenet', include_top=False, pooling='avg')
    X, Y = [], []

    print("--- Starting Deep Scan of Dataset ---")
    
    for category in categories:
        category_path = os.path.join(DATA_PATH, category)
        if not os.path.exists(category_path):
            print(f"Warning: Folder {category_path} not found.")
            continue
        
        count = 0
        # os.walk goes through all subfolders (like b1, b3, etc.)
        for root, dirs, files in os.walk(category_path):
            for filename in files:
                # Check if it's a common image format
                if filename.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.dcm')):
                    img_path = os.path.join(root, filename)
                    
                    # Read the image
                    img = cv2.imread(img_path)
                    
                    if img is not None:
                        # Preprocess image for ResNet50
                        img = cv2.resize(img, (150, 150))
                        img = preprocess_input(img.astype('float32'))
                        
                        # Extract features (turn image into 2048 numbers)
                        feature = resnet.predict(np.expand_dims(img, axis=0), verbose=0)
                        
                        X.append(feature.flatten())
                        Y.append(categories.index(category))
                        count += 1
                    else:
                        print(f"   [!] Skipping unreadable file: {filename}")
        
        print(f"✅ Found and processed {count} images for {category}")

    return np.array(X), np.array(Y)

# --- EXECUTION START ---

X, y = load_and_extract()

if len(X) < 2:
    print("\n❌ ERROR: No images were found in the subfolders.")
    print("Please double check that images are inside Dataset/BIRAD1/b1/, etc.")
else:
    print(f"\n📊 Total Images Loaded: {len(X)}. Starting Balancing (SMOTE)...")
    
    # SMOTE to handle imbalanced data
    # k_neighbors=1 allows training even with very few images
    smote = SMOTE(k_neighbors=1 if len(X) > 5 else 0) 
    X_res, y_res = smote.fit_resample(X, y)
    
    # Reshape for the LSTM layer (Samples, TimeSteps, Features)
    X_res = X_res.reshape(X_res.shape[0], 1, X_res.shape[1])

    print("🧠 Building Hybrid CNN+LSTM Model...")
    model = tf.keras.Sequential([
        tf.keras.layers.LSTM(128, input_shape=(1, 2048), return_sequences=False),
        tf.keras.layers.Dense(256, activation='relu'),
        tf.keras.layers.Dropout(0.5),
        tf.keras.layers.Dense(len(categories), activation='softmax')
    ])

    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    
    print("🚀 Training Started...")
    model.fit(X_res, y_res, epochs=10, batch_size=8)
    
    # Save the final model
    os.makedirs('models', exist_ok=True)
    model.save('models/hybrid_model.h5')
    import json
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# --- NEW: CALCULATE PERFORMANCE METRICS ---
print("\n📊 Calculating Performance Metrics...")

# 1. Get predictions for the data we just trained on
y_pred_probs = model.predict(X_res, verbose=0)
y_pred = np.argmax(y_pred_probs, axis=1)

# 2. Calculate the 4 professional scores
stats = {
    "accuracy": round(accuracy_score(y_res, y_pred) * 100, 1),
    "precision": round(precision_score(y_res, y_pred, average='weighted') * 100, 1),
    "recall": round(recall_score(y_res, y_pred, average='weighted') * 100, 1),
    "f1": round(f1_score(y_res, y_pred, average='weighted') * 100, 1)
}

# 3. Save metrics to a file for the Web UI
with open('models/metrics.json', 'w') as f:
    json.dump(stats, f)

print(f"✅ Performance Saved: Acc:{stats['accuracy']}% | Pre:{stats['precision']}%")
print("✨ ALL DONE! Now you can run app.py")
print("\n✨ SUCCESS! Model saved in 'models/hybrid_model.h5'")