# Multimodal Stress Detection

This project is designed for multimodal stress detection. It was recently analyzed and fixed for several critical issues that were causing model overfitting and producing misleading 100% accuracy scores.

## Issues and Fixes

Here is a summary of the bugs that were present and how they were fixed:

**1. No Validation Set:**

*   **Problem:** The original training script trained the model on the entire dataset without a separate validation set. This meant the model's performance was not being evaluated on unseen data, leading to overfitting.
*   **Fix:** The training script at `src/train.py` was modified to split the data into an 80% training set and a 20% validation set. A validation loop was also added to evaluate the model's performance on the validation set after each epoch.

**2. Data Leakage Due to Subject Overlap:**

*   **Problem:** The most significant issue was data leakage. The original code did not separate data by subject, so data from the same person could appear in both the training and validation sets. This allowed the model to "memorize" individual subjects' data instead of learning a general stress-detection pattern, resulting in an artificially high accuracy.
*   **Fix:** A "subject-aware" data splitting strategy was implemented:
    *   The data loaders at `src/data/deap_loader.py` and `src/data/wesad_loader.py` were modified to include the subject ID for each data sample.
    *   The training script `src/train.py` was updated to use these subject IDs to ensure that all data from any given subject is strictly in either the training set or the validation set, but not both.

**3. Missing `CombinedDataset` File:**

*   **Problem:** The file `src/data/combined_dataset.py` was missing, which would have caused an error when running the training script.
*   **Fix:** This file was recreated with a `CombinedDataset` class that properly combines the WESAD and DEAP datasets.