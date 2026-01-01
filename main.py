# Omer Sabag Fine 314731654
# Gilad Ben Yehuda 315043935

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from neural_network import SingleLayerNN
from id3 import ID3Tree

def experiment_neural_network(X_train, y_train, X_test, y_test):
    print("\n--- Neural Network Experiments ---")
    
    learning_rates = [0.1, 0.01, 0.001]
    initializations = ['normal', 'uniform']
    
    best_acc = 0
    best_model = None
    best_params = {}
    
    results = []

    for lr in learning_rates:
        for init in initializations:
            print(f"Training NN with LR={lr}, Init={init}...")
            nn = SingleLayerNN(input_size=X_train.shape[1], learning_rate=lr, init_method=init)
            train_loss, test_loss = nn.train(X_train, y_train, X_test, y_test, epochs=1000)
            
            # Evaluate
            train_preds = nn.predict(X_train)
            test_preds = nn.predict(X_test)
            
            train_acc = np.mean(train_preds.flatten() == y_train.flatten())
            test_acc = np.mean(test_preds.flatten() == y_test.flatten())
            
            print(f"  -> Train Acc: {train_acc:.4f}, Test Acc: {test_acc:.4f}")
            
            results.append({
                'lr': lr, 'init': init,
                'train_loss': train_loss, 'test_loss': test_loss,
                'train_acc': train_acc, 'test_acc': test_acc,
                'model': nn
            })
            
            if test_acc > best_acc:
                best_acc = test_acc
                best_model = nn
                best_params = {'lr': lr, 'init': init}

    # Plotting for the best model vs others (or just the best one)
    # Let's plot all interesting curves
    plt.figure(figsize=(10, 6))
    for res in results:
        label = f"LR={res['lr']}, Init={res['init']} (Test Acc={res['test_acc']:.2f})"
        plt.plot(res['train_loss'], label=label)
    
    plt.title("Neural Network Training Loss per Epoch")
    plt.xlabel("Epochs")
    plt.ylabel("Cross-Entropy Loss")
    plt.legend()
    plt.grid(True)
    plt.savefig('nn_loss_comparison.png')
    print("Saved nn_loss_comparison.png")
    
    print("\nBest NN Configuration:")
    print(f"  LR: {best_params['lr']}, Init: {best_params['init']}")
    print(f"  Best Test Accuracy: {best_acc:.4f}")
    
    return best_model, best_acc, best_params

def experiment_id3(X_train, y_train, X_test, y_test):
    print("\n--- ID3 Decision Tree Experiments ---")
    tree = ID3Tree(min_samples_split=2, max_depth=5) # Restricting depth slightly to avoid extreme overfitting/time
    tree.fit(X_train, y_train)
    
    train_preds = tree.predict(X_train)
    test_preds = tree.predict(X_test)
    
    train_acc = np.mean(train_preds == y_train)
    test_acc = np.mean(test_preds == y_test)
    
    print(f"ID3 Tree Results:")
    print(f"  Train Acc: {train_acc:.4f}")
    print(f"  Test Acc: {test_acc:.4f}")
    
    print("Tree Structure:")
    tree.print_tree()
    
    return tree, test_acc

def main():
    # 1. Load Data
    data = load_breast_cancer()
    X, y = data.data, data.target
    print(f"Dataset Loaded. Shape: {X.shape}, Classes: {np.unique(y)}")
    
    # 2. Split Data (80/20)
    # The assignment says "split to 80% train and 20% test"
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Standardize data for Neural Network (Critical for gradient descent)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # 3. Training & Evaluation
    
    # Neural Network (Use scaled data)
    best_nn, nn_acc, nn_params = experiment_neural_network(X_train_scaled, y_train, X_test_scaled, y_test)
    
    # ID3 (Use original data - trees don't need scaling usually, though it doesn't hurt)
    # Using original data preserves interpretability of thresholds
    id3_model, id3_acc = experiment_id3(X_train, y_train, X_test, y_test)
    
    # 4. Comparison
    print("\n--- Final Comparison ---")
    print(f"Neural Network Accuracy: {nn_acc:.4f}")
    print(f"ID3 Decision Tree Accuracy: {id3_acc:.4f}")
    
    # Bar chart for comparison
    plt.figure(figsize=(6, 4))
    models = ['Neural Network', 'ID3 Tree']
    accuracies = [nn_acc, id3_acc]
    plt.bar(models, accuracies, color=['blue', 'green'])
    plt.ylabel('Test Accuracy')
    plt.title('Performance Comparison: NN vs ID3')
    plt.ylim(0, 1.1)
    for i, v in enumerate(accuracies):
        plt.text(i, v + 0.02, f"{v:.2f}", ha='center')
    plt.savefig('model_comparison.png')
    print("Saved model_comparison.png")

if __name__ == "__main__":
    main()
