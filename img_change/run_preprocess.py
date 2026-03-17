import numpy as np
from pingchange import preprocess_image

def main():
    # naumber/0.png を処理
    image_path = 'naumber/0.png'
    processed_data = preprocess_image(image_path)
    
    # 処理結果を print で表示（最初の10要素）
    print("Preprocessed Data (first 10 elements):")
    print(processed_data[0][:10])
    
    # 処理結果を processed_data.npy という名前で保存
    save_path = 'processed_data.npy'
    np.save(save_path, processed_data)
    print(f"\nResult saved to {save_path}")

if __name__ == "__main__":
    main()
