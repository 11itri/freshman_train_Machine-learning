import cv2
import os
import numpy as np
from pathlib import Path

def process_in_img(input_dir, output_dir):
    """
    input_dir 内の画像を 28x28 グレースケール、白黒反転して output_dir に保存する
    """
    input_path = Path(input_dir)
    output_path = Path(output_dir)

    # 出力先ディレクトリを作成
    output_path.mkdir(parents=True, exist_ok=True)

    # 入力ディレクトリ内の全画像を取得 (png, jpg, jpeg)
    image_files = []
    for ext in ['*.png', '*.jpg', '*.jpeg']:
        image_files.extend(list(input_path.glob(ext)))

    print(f"Processing in_img: found {len(image_files)} images.")

    for img_file in image_files:
        try:
            # 日本語パス対応の読み込み
            img_array = np.fromfile(str(img_file), np.uint8)
            img = cv2.imdecode(img_array, cv2.IMREAD_GRAYSCALE)

            if img is None:
                print(f"  Warning: Could not read {img_file.name}")
                continue

            # 1. 白黒反転 (255 - pixel_value)
            # 白背景(255) -> 黒(0), 黒文字(0) -> 白(255)
            img_inverted = cv2.bitwise_not(img)

            # 2. 28x28 にリサイズ
            # 機械学習(MNIST)等で一般的に使われる INTER_AREA を使用
            img_resized = cv2.resize(img_inverted, (28, 28), interpolation=cv2.INTER_AREA)

            # 3. 保存
            # 出力先は img_change 直下
            save_path = output_path / img_file.name
            
            # 日本語パス対応の保存
            _, img_encoded = cv2.imencode('.png', img_resized)
            img_encoded.tofile(str(save_path))
            print(f"  Processed: {img_file.name}")

        except Exception as e:
            print(f"  Error processing {img_file.name}: {e}")

    print("\nProcessing complete.")

if __name__ == "__main__":
    INPUT_DIR = "in_img"
    OUTPUT_DIR = "img_change"
    
    process_in_img(INPUT_DIR, OUTPUT_DIR)
