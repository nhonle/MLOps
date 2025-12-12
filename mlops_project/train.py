import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
import argparse
import os

def load_data(path='data/data.csv'):
    df = pd.read_csv(path)
    X = df.drop(columns=['target'])
    y = df['target']
    return X, y

def train(save_model=True, n_estimators=100, max_depth=None, random_state=42):
    X, y = load_data()
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=random_state)
    mlflow.set_experiment('mlops_project_experiment')
    with mlflow.start_run():
        clf = RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth, random_state=random_state)
        clf.fit(X_train, y_train)
        preds = clf.predict(X_val)
        acc = accuracy_score(y_val, preds)
        f1 = f1_score(y_val, preds)
        mlflow.log_param('n_estimators', n_estimators)
        mlflow.log_param('max_depth', max_depth)
        mlflow.log_metric('accuracy', acc)
        mlflow.log_metric('f1', f1)
        if save_model:
            mlflow.sklearn.log_model(clf, 'model')
        print(f'Training done. acc={acc:.4f}, f1={f1:.4f}')

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--n_estimators', type=int, default=100)
    parser.add_argument('--max_depth', type=int, default=None)
    args = parser.parse_args()
    os.makedirs('data', exist_ok=True)
    train(n_estimators=args.n_estimators, max_depth=args.max_depth)
