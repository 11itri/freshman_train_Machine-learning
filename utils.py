import cv2
import numpy as np
import os

def preprocess_image(image_path, size=(28, 28)):
    """
    画像を読み込み、グレースケール化、リサイズ、平坦化を行う。
    """
    # 画像の読み込み (日本語パス対応のために numpy を経由)
    img_array = np.fromfile(image_path, np.uint8)
    img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
    
    if img is None:
        return None
    
    # グレースケール化
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # 二値化 (背景が白、文字が黒の場合を考慮して反転させる必要があるかもしれないが、
    # 計画書には「グレースケール化、リサイズ、平坦化」とあるので、まずはそれに従う)
    # MNISTなどは背景が黒(0)、文字が白(255)なので、それに合わせるのが一般的。
    # ここでは単純にリサイズと正規化を行う。
    
    # リサイズ
    resized = cv2.resize(gray, size, interpolation=cv2.INTER_AREA)
    
    # 正規化 (0-255 -> 0.0-1.0)
    normalized = resized.astype(np.float32) / 255.0
    
    # 平坦化
    flattened = normalized.flatten()
    
    return flattened

def load_dataset(base_dir, labels=range(10)):
    """
    ディレクトリ構造から学習データを読み込む。
    base_dir/0, base_dir/1, ... 
    """
    data = []
    target = []
    
    for label in labels:
        dir_path = os.path.join(base_dir, str(label))
        if not os.path.exists(dir_path):
            continue
            
        for filename in os.listdir(dir_path):
            if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
                file_path = os.path.join(dir_path, filename)
                features = preprocess_image(file_path)
                if features is not None:
                    data.append(features)
                    target.append(label)
                    
    return np.array(data), np.array(target)
