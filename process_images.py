import cv2
import os
import glob
from pathlib import Path

def process_images(input_root, output_root):
    """
    input_root 内の数字画像を 28x28 グレースケール、白黒反転して output_root に保存する
    """
    # 入力と出力のディレクトリを Path オブジェクトにする
    input_path = Path(input_root)
    output_path = Path(output_root)

    # 出力ルートディレクトリを作成
    output_path.mkdir(parents=True, exist_ok=True)

    # 0-9 の各ディレクトリを処理
    for i in range(10):
        digit_dir = str(i)
        src_dir = input_path / digit_dir
        dst_dir = output_path / digit_dir

        # 出力先のサブディレクトリ (0-9) を作成
        dst_dir.mkdir(parents=True, exist_ok=True)

        # 対応するディレクトリ内の全画像を取得 (png, jpg, jpeg)
        image_files = []
        for ext in ['*.png', '*.jpg', '*.jpeg']:
            image_files.extend(list(src_dir.glob(ext)))

        print(f"Processing digit {i}: found {len(image_files)} images.")

        for img_file in image_files:
            # 画像の読み込み (日本語パス対応のために numpy を経由して読み込む場合もあるが、標準的な環境なら cv2.imread で試行)
            # 日本語ファイル名が含まれるため、np.fromfile を使用した安全な読み込みを推奨
            import numpy as np
            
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
                save_path = dst_dir / img_file.name
                
                # 日本語パス対応の保存
                _, img_encoded = cv2.imencode('.png', img_resized)
                img_encoded.tofile(str(save_path))

            except Exception as e:
                print(f"  Error processing {img_file.name}: {e}")

    print("\nProcessing complete.")

if __name__ == "__main__":
    INPUT_DIR = "pre_number"
    OUTPUT_DIR = "img_change"
    
    process_images(INPUT_DIR, OUTPUT_DIR)
