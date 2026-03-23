import os
import joblib
from sklearn import svm
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from utils import load_dataset

def train_model(data_dir, model_path='digit_model.pkl'):
    """
    データセットを読み込み、SVMモデルを学習させて保存する。
    """
    print(f"Loading dataset from {data_dir}...")
    X, y = load_dataset(data_dir)
    
    if len(X) == 0:
        print("Error: No data found.")
        return
    
    print(f"Loaded {len(X)} images.")
    
    # 訓練データとテストデータに分割 (精度確認のため)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    print("Training SVM model...")
    # RBFカーネルを使用
    model = svm.SVC(kernel='rbf', gamma='scale', C=10.0, probability=True)
    model.fit(X_train, y_train)
    
    # 評価
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Validation Accuracy: {accuracy:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    # 全データで再学習 (モデル保存用)
    print("Retraining on full dataset...")
    model.fit(X, y)
    
    # モデルの保存
    joblib.dump(model, model_path)
    print(f"Model saved to {model_path}")

if __name__ == "__main__":
    DATA_DIR = 'pre_number'
    MODEL_PATH = 'digit_model.pkl'
    train_model(DATA_DIR, MODEL_PATH)
