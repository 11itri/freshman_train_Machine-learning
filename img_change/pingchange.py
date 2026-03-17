from PIL import Image, ImageOps
import numpy as np

def preprocess_image(image_path):
    # 1. 画像を読み込み、グレースケール（Lモード）に変換
    img = Image.open(image_path).convert('L')
    
    # 2. $28 \times 28$ ピクセルにリサイズ
    # Image.LANCZOSは高品質なリサイズフィルタです
    img = img.resize((28, 28), Image.LANCZOS)
    
    # 3. 色を反転（白地に黒文字を、黒地に白文字へ）
    # ※もし最初から黒背景に白文字で描いているなら、この行は不要です
    # img = ImageOps.invert(img)
    
    # 4. NumPy配列に変換
    img_array = np.array(img)
    
    # 5. 正規化（0-255の値を 0.0-1.0 の範囲にする）
    img_array = img_array.astype('float32') / 255.0
    
    # 6. モデルが読み込める形（1, 28, 28, 1）などに形を整える
    # ここでは例として 1次元の (1, 784) に変換
    processed_data = img_array.reshape(1, 784)
    
    return processed_data

# 実行例
# data = preprocess_image('my_digit.png')
# print(data.shape) # (1, 784) と表示されれば成功！