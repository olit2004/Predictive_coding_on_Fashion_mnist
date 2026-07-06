import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
import numpy as np
import pickle
from network import PredictiveCodingNetwork
from training import Trainer

def load_fashion_mnist(data_dir="archive "):
    print(f"Loading Fashion MNIST from '{data_dir}'...")
    # Load labels
    with open(os.path.join(data_dir, "train-labels-idx1-ubyte"), "rb") as f:
        y_train = np.frombuffer(f.read(), dtype=np.uint8, offset=8)
    with open(os.path.join(data_dir, "t10k-labels-idx1-ubyte"), "rb") as f:
        y_test = np.frombuffer(f.read(), dtype=np.uint8, offset=8)
        
    # Load images
    with open(os.path.join(data_dir, "train-images-idx3-ubyte"), "rb") as f:
        x_train = np.frombuffer(f.read(), dtype=np.uint8, offset=16).reshape(len(y_train), 784)
    with open(os.path.join(data_dir, "t10k-images-idx3-ubyte"), "rb") as f:
        x_test = np.frombuffer(f.read(), dtype=np.uint8, offset=16).reshape(len(y_test), 784)
        
    return (x_train, y_train), (x_test, y_test)

def one_hot(y, num_classes=10):
    vec = np.zeros((len(y), num_classes), dtype=np.float32)
    vec[np.arange(len(y)), y] = 1.0
    return vec

def main():
    try:
        (x_train, y_train), (x_test, y_test) = load_fashion_mnist()
    except Exception as e:
        print(f"Failed to load data: {e}")

    x_train = x_train.astype(np.float32) / 255.0
    x_test = x_test.astype(np.float32) / 255.0
    
    
    # Initialize network and trainer
    net = PredictiveCodingNetwork()
    trainer = Trainer(net)
    print("Starting Training Loop...")
    
    num_epochs = 5
    batch_size = 64
    train_size = len(x_train)
    test_size = len(x_test)
    
    for epoch in range(num_epochs):
        print(f"\n--- Epoch {epoch+1}/{num_epochs} ---")
        
        # Shuffle training data
        indices = np.random.permutation(train_size)
        x_train_shuffled = x_train[indices]
        y_train_shuffled = y_train[indices]
        
        total_loss = 0.0
        correct = 0
        
        # Training Phase
        batch_idx = 0
        for i in range(0, train_size, batch_size):
            images = x_train_shuffled[i:i+batch_size]
            label_idxs = y_train_shuffled[i:i+batch_size]
            
            # One-hot encode the batch
            targets = one_hot(label_idxs, 10)
            
            # Train on this batch
            prediction = trainer.train_step(images, targets)
            
            # Compute Cross-Entropy loss (average over batch)
            loss = -np.mean(np.sum(targets * np.log(prediction + 1e-9), axis=1))
            total_loss += loss * len(images) # accumulate total sum of errors
            
            # Check accuracy
            pred_classes = np.argmax(prediction, axis=1)
            correct += np.sum(pred_classes == label_idxs)
            
            batch_idx += 1
            if batch_idx % 100 == 0:
                print(f"  Processed {min(i+batch_size, train_size)}/{train_size} images...")
            
        # Epoch Train Stats
        train_loss = total_loss / train_size
        train_acc = correct / train_size * 100
        print(f"Epoch {epoch+1} Train Loss: {train_loss:.4f} - Train Acc: {train_acc:.1f}%")
                
        # Evaluation Phase
        print("Evaluating on full test set...")
        test_correct = 0
        
        for i in range(0, test_size, batch_size):
            images = x_test[i:i+batch_size]
            label_idxs = y_test[i:i+batch_size]
            
            prediction = trainer.evaluate_step(images)
            pred_classes = np.argmax(prediction, axis=1)
            test_correct += np.sum(pred_classes == label_idxs)
                
        print(f"Epoch {epoch+1} Test Accuracy: {test_correct / test_size * 100:.1f}%")
            
    print("\nTraining completed.")
    
    # Save the trained model
    print("Saving the trained network to 'pcn_model.pkl'...")
    with open("pcn_model.pkl", "wb") as f:
        pickle.dump(net, f)
    print("Model saved successfully!")

if __name__ == "__main__":
    main()
