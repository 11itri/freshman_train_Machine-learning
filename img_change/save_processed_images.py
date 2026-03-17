from PIL import Image
import numpy as np
from pingchange import preprocess_image
import os

def main():
    for i in range(10):
        input_path = f'naumber/{i}.png'
        if not os.path.exists(input_path):
            print(f"Warning: {input_path} not found.")
            continue
            
        # preprocess_image を使用して画像を処理 (1, 784)
        processed_data = preprocess_image(input_path)
        
        # 1x784 を 28x28 にリシェイプ
        img_array = processed_data.reshape(28, 28)
        
        # 0-1 の値を 0-255 に戻す
        img_array = (img_array * 255).astype(np.uint8)
        
        # Pillow を使用して画像として保存
        img = Image.fromarray(img_array, mode='L')
        output_path = f'processed_{i}.png'
        img.save(output_path)
        print(f'Saved: {output_path}')

if __name__ == '__main__':
    main()
