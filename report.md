# Introduction to Statistical Machine Learning - Assignment Report

**Students:**
- Omer Sabag Fine (ID: 314731654)
- Gilad Ben Yehuda (ID: 315043935)

## Part 1: Single-Layer Neural Network

### Implementation Details
We implemented a single-layer neural network with a sigmoid activation function and cross-entropy loss.
- **Weights Initialization**: We supported both `normal` (small random values from normal distribution) and `uniform` (small random values from uniform distribution).
- **Optimization**: Gradient Descent was used to update weights and biases manually (no automatic differentiation frameworks).
- **Stopping Condition**: We used a fixed number of epochs (1000) which was sufficient for convergence on this dataset.

### Experimentation & Results
We tested learning rates of `[0.1, 0.01, 0.001]` and two initialization methods.

**Loss Curves:**
![Loss Comparison](nn_loss_comparison.png)

*Analysis of Plots:*
- Higher learning rates (0.1) converged very quickly but showed some oscillation or slightly higher final loss in some runs.
- The learning rate of **0.01** provided the most stable and accurate convergence, achieving the best test accuracy.
- Extremely small learning rates (0.001) were too slow, failing to converge fully within 1000 epochs.
- Initialization method had a minor impact compared to learning rate, but `normal` initialization slightly outperformed `uniform` in the best configuration.

**Best Configuration:**
- **Learning Rate**: 0.01
- **Initialization**: Normal
- **Test Accuracy**: 99.12%

## Part 2: ID3 Algorithm

### Implementation Details
We implemented the ID3 algorithm supporting both categorical and numerical data.
- **Splitting Criterion**: Information Gain using Entropy.
- **Numerical Features**: We handled continuous features by iterating through unique values (or a subset) to find the best binary split threshold.
- **Tree Depth**: Restricted to a maximum depth of 5 to prevent overfitting, although the algorithm can grow deeper.

### Results
- **Training Accuracy**: 99.34%
- **Test Accuracy**: 92.98%
- The tree structure (printed in the code output) shows that `Mean Concave Points` (Feature 7) and `Worst Radius` (Feature 20) were among the most discriminative features used near the root.

## Part 3: Comparison

### Methodology
- Dataset: Wisconsin Breast Cancer Dataset (Sklearn).
- Split: 80% Train, 20% Test.
- Preprocessing:
    - **Neural Network**: Data was standardized (scaled to mean=0, variance=1) to ensure proper convergence of Gradient Descent.
    - **ID3**: Original data was used as Decision Trees are invariant to feature scaling.

### Performance Comparison

![Model Comparison](model_comparison.png)

| Model | Test Accuracy |
|-------|---------------|
| Single-Layer Neural Network | **99.12%** |
| ID3 Decision Tree | 92.98% |

### Discussion
- **Strengths of Neural Network**:
    - Achieved significantly higher accuracy on this dataset.
    - The decision boundary can be smooth and linear (in the input space before sigmoid) or non-linear if more layers were added, but even a single layer (Logistic Regression equivalent) fitted this data very well, suggesting the classes are largely linearly separable in the high-dimensional space.
- **Weaknesses of Neural Network**:
    - Requires feature scaling.
    - Black-box nature (harder to interpret individual weights).
    - Sensitive to hyperparameters (Learning Rate).

- **Strengths of ID3**:
    - Highly interpretable outputs (we can trace the rules).
    - No need for data scaling.
    - Handles non-linear relationships naturally via splits.
- **Weaknesses of ID3**:
    - Prone to overfitting (though we limited depth).
    - In this case, slightly lower accuracy suggests the greedy splitting strategy might not have found the global optimal separation compared to the gradient-based optimization.

## Conclusion
Both algorithms were successfully implemented and trained. The Single-Layer Neural Network outperformed the ID3 Decision Tree on the Breast Cancer dataset, achieving near-perfect classification accuracy.
