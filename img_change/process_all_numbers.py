import os
import numpy as np
from pingchange import preprocess_image

def main():
    image_dir = 'naumber'
    processed_list = []
    
    # 0.png から 9.png までを順番に処理
    for i in range(10):
        filename = f"{i}.png"
        path = os.path.join(image_dir, filename)
        
        if os.path.exists(path):
            data = preprocess_image(path)
            processed_list.append(data)
            
            # 結果を画面に表示（ファイル名、形状、代表値（平均値））
            print(f"Processed: {filename}, Shape: {data.shape}, Mean: {data.mean():.4f}")
        else:
            print(f"Warning: {filename} not found.")

    # 全てのデータを一つの NumPy 配列にまとめる (10, 784)
    if processed_list:
        all_processed_numbers = np.vstack(processed_list)
        print(f"\nFinal Shape: {all_processed_numbers.shape}")
        
        # ファイルに保存
        save_path = 'all_processed_numbers.npy'
        np.save(save_path, all_processed_numbers)
        print(f"Saved all processed data to {save_path}")
    else:
        print("No images were processed.")

if __name__ == "__main__":
    main()
