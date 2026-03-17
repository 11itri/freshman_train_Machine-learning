import numpy as np
from pingchange import preprocess_image

def test_preprocess():
    image_path = 'naumber/0.png'
    print(f"Testing with: {image_path}")
    
    try:
        # 1. 実行テスト
        data = preprocess_image(image_path)
        print("Function executed successfully.")
        
        # 2. 形状の確認
        expected_shape = (1, 784)
        if data.shape == expected_shape:
            print(f"Shape check PASSED: {data.shape}")
        else:
            print(f"Shape check FAILED: expected {expected_shape}, got {data.shape}")
            
        # 3. 値の範囲の確認
        min_val = np.min(data)
        max_val = np.max(data)
        if 0.0 <= min_val <= 1.0 and 0.0 <= max_val <= 1.0:
            print(f"Range check PASSED: min={min_val}, max={max_val}")
        else:
            print(f"Range check FAILED: min={min_val}, max={max_val}")
            
    except Exception as e:
        print(f"An error occurred: {e}")

if __name__ == "__main__":
    test_preprocess()
