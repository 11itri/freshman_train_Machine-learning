import cv2
import numpy as np
import os
import random

def get_bounding_box(binary_img):
    """
    二値化画像から最も大きい輪郭を見つけてバウンディングボックスを返す
    """
    # 輪郭抽出
    contours, _ = cv2.findContours(binary_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    
    # 面積が最大の輪郭を見つける
    max_contour = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(max_contour)
    
    # ノイズ対策：あまりにも小さい場合は無視
    if w < 5 and h < 5:
        return None
        
    return x, y, w, h

def augment_image(img, augment=False):
    """
    データ拡張: ランダムな微小回転と平行移動
    """
    if not augment:
        return img
        
    h, w = img.shape
    
    # 回転 (-10 から 10度)
    angle = random.uniform(-10, 10)
    # 平行移動 (-2 から 2 ピクセル)
    tx = random.uniform(-2, 2)
    ty = random.uniform(-2, 2)
    
    M = cv2.getRotationMatrix2D((w/2, h/2), angle, 1)
    M[0, 2] += tx
    M[1, 2] += ty
    
    aug_img = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return aug_img

def preprocess_image(image_path, size=(28, 28), augment=False):
    """
    画像を読み込み、文字部分のクロッピング、センタリング、リサイズを行う。
    """
    # 日本語パス対応
    img_array = np.fromfile(image_path, np.uint8)
    img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
    
    if img is None:
        return None
        
    # グレースケール化
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # 二値化 (大津の二値化)
    # 背景が白、文字が黒の場合が多いので、THRESH_BINARY_INV で文字を白(255)にする
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    
    # 輪郭抽出とクロッピング
    bbox = get_bounding_box(binary)
    
    if bbox is not None:
        x, y, w, h = bbox
        cropped = binary[y:y+h, x:x+w]
    else:
        cropped = binary
        h, w = cropped.shape
        
    # アスペクト比を維持したままパディングして正方形にする
    max_side = max(h, w)
    
    # 余白を作る (20%程度の余白)
    pad = int(max_side * 0.2)
    padded_size = max_side + pad * 2
    
    # 黒背景の正方形画像を作成
    square = np.zeros((padded_size, padded_size), dtype=np.uint8)
    
    # 中央に配置
    y_offset = (padded_size - h) // 2
    x_offset = (padded_size - w) // 2
    square[y_offset:y_offset+h, x_offset:x_offset+w] = cropped
    
    # データ拡張
    if augment:
        square = augment_image(square, augment=True)
        
    # 指定サイズにリサイズ
    resized = cv2.resize(square, size, interpolation=cv2.INTER_AREA)
    
    # HOG特徴量の抽出
    # ブロックサイズ、セルサイズ等を 28x28 画像に合わせて設定
    win_size = (28, 28)
    block_size = (14, 14)
    block_stride = (7, 7)
    cell_size = (7, 7)
    nbins = 9
    hog = cv2.HOGDescriptor(win_size, block_size, block_stride, cell_size, nbins)
    
    # HOGを計算して1次元配列にする
    hog_features = hog.compute(resized).flatten()
    
    # ピクセル値の特徴量も結合する（HOGだけで不十分な場合を考慮）
    normalized = resized.astype(np.float32) / 255.0
    pixel_features = normalized.flatten()
    
    # 特徴量の結合
    features = np.concatenate((hog_features, pixel_features))
    
    return features

def load_dataset(base_dir, labels=range(10), augment_factor=10):
    """
    ディレクトリ構造から学習データを読み込む。
    base_dir/0, base_dir/1, ... 
    augment_factor: 各画像に対して何倍のデータ拡張を行うか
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
                
                # 元の画像
                features = preprocess_image(file_path, augment=False)
                if features is not None:
                    data.append(features)
                    target.append(label)
                
                # データ拡張
                for _ in range(augment_factor - 1):
                    aug_features = preprocess_image(file_path, augment=True)
                    if aug_features is not None:
                        data.append(aug_features)
                        target.append(label)
                        
    return np.array(data), np.array(target)
