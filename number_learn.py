import os
import sys
import numpy as np
from PIL import Image

try:
    from sklearn.linear_model import LogisticRegression
except ImportError:
    print("Error: scikit-learn is not installed. Please install it using 'pip install scikit-learn'.")
    sys.exit(1)

def load_and_preprocess_images(base_path):
    """
    number/imagetolearn ディレクトリ内の画像を読み込み、前処理を行います。
    """
    images = []
    labels = []
    
    for i in range(10):
        filename = f"processed_{i}.png"
        filepath = os.path.join(base_path, filename)
        
        if not os.path.exists(filepath):
            print(f"Warning: {filepath} not found. Skipping.")
            continue
            
        # 画像の読み込み
        img = Image.open(filepath).convert('L') # グレースケール化
        
        # [0, 1] に正規化し、784次元のベクトルに変換
        img_array = np.array(img).astype(np.float32) / 255.0
        img_vector = img_array.flatten()
        
        if img_vector.shape[0] != 784:
            # 28x28 ではない場合はリサイズを検討するか、エラーを出力
            print(f"Warning: {filename} has unexpected size {img_vector.shape[0]}. Resizing to 784.")
            img = img.resize((28, 28))
            img_vector = (np.array(img).astype(np.float32) / 255.0).flatten()

        images.append(img_vector)
        labels.append(i)
        
    return np.array(images), np.array(labels)

def main():
    # データディレクトリのパス
    # 実行ディレクトリからの相対パスを考慮
    base_dir = os.path.dirname(os.path.abspath(__file__))
    image_dir = os.path.join(base_dir, "imagetolearn")
    
    print(f"Loading data from: {image_dir}")
    X, y = load_and_preprocess_images(image_dir)
    
    if len(X) == 0:
        print("Error: No training data found.")
        return

    # モデルの構築と学習
    # サンプル数が少ないため、デフォルト設定を使用
    print("Training Logistic Regression model...")
    model = LogisticRegression(max_iter=1000)
    model.fit(X, y)
    
    # 学習完了メッセージ
    print("Learning completed successfully.")
    
    # 精度（Accuracy）の計算
    score = model.score(X, y)
    print(f"Accuracy on training data: {score:.4f}")
    
    # 各サンプルのラベルと予測結果を出力
    print("\nPredictions for each sample:")
    predictions = model.predict(X)
    print("Label | Prediction | Match")
    print("-" * 25)
    for true_label, pred_label in zip(y, predictions):
        match = "Yes" if true_label == pred_label else "No"
        print(f"  {true_label}   |     {pred_label}      | {match}")

if __name__ == "__main__":
    main()
