from sklearn.datasets import make_classification
import pandas as pd
import joblib
import os

def generate(save_path='data.csv', n_samples=1000, n_features=20, random_state=42):
    X, y = make_classification(n_samples=n_samples, n_features=n_features, n_informative=10,
                               n_redundant=2, n_classes=2, random_state=random_state)
    df = pd.DataFrame(X, columns=[f'feat_{i}' for i in range(X.shape[1])])
    df['target'] = y
    os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
    df.to_csv(save_path, index=False)
    print(f'Dataset saved to {save_path} (shape: {df.shape})')

if __name__ == '__main__':
    generate('data/data.csv', n_samples=2000, n_features=20)
