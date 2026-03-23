import os
import joblib
import numpy as np
from utils import preprocess_image

def predict_images(test_dir, model_path='digit_model.pkl'):
    """
    テストディレクトリ内の画像に対して予測を行う。
    """
    if not os.path.exists(model_path):
        print(f"Error: Model file {model_path} not found.")
        return
    
    # モデルのロード
    model = joblib.load(model_path)
    
    if not os.path.exists(test_dir):
        print(f"Error: Test directory {test_dir} not found.")
        return
    
    print(f"{'Filename':<30} | {'Predicted Digit':<15}")
    print("-" * 50)
    
    # テストディレクトリ内の画像を推論
    for filename in sorted(os.listdir(test_dir)):
        if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
            file_path = os.path.join(test_dir, filename)
            features = preprocess_image(file_path)
            
            if features is not None:
                # 推論 (1サンプルなので reshape する)
                prediction = model.predict([features])[0]
                print(f"{filename:<30} | {prediction:<15}")

if __name__ == "__main__":
    TEST_DIR = 'img_change/checkdata'
    MODEL_PATH = 'digit_model.pkl'
    predict_images(TEST_DIR, MODEL_PATH)
