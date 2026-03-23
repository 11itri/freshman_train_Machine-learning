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
    
    # ヘッダーの出力
    print(f"{'Filename':<30} | Top 3 Predictions (Class: Confidence)")
    print("-" * 75)
    
    # テストディレクトリ内の画像を推論
    for filename in sorted(os.listdir(test_dir)):
        if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
            file_path = os.path.join(test_dir, filename)
            features = preprocess_image(file_path)
            
            if features is not None:
                # 推論 (1サンプルなので reshape する)
                features_reshaped = [features]
                
                # 信頼度（確率）の取得
                if hasattr(model, "predict_proba"):
                    probabilities = model.predict_proba(features_reshaped)[0]
                    # クラス名を取得
                    classes = model.classes_
                    
                    # 確率の高い順にインデックスをソートし、上位3つを取得
                    top_indices = np.argsort(probabilities)[::-1][:3]
                    
                    top_predictions = []
                    for idx in top_indices:
                        class_name = classes[idx]
                        confidence = probabilities[idx]
                        top_predictions.append(f"{class_name}: {confidence:.4f}")
                    
                    predictions_str = " | ".join(top_predictions)
                    print(f"{filename:<30} | {predictions_str}")
                else:
                    prediction = model.predict(features_reshaped)[0]
                    print(f"{filename:<30} | {prediction:<10} | {'N/A':<10}")

if __name__ == "__main__":
    TEST_DIR = 'img_change/checkdata'
    MODEL_PATH = 'digit_model.pkl'
    predict_images(TEST_DIR, MODEL_PATH)
