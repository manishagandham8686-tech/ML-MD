import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# step-1:load the dataset
print("Data validation and Dimensionality Reduction")
print("-"*50)

# Dynamically search for the uploaded file in the workspace, checking the most recent version first
possible_names = [
    "input-data.csv (2).txt",
    "input-data.csv (1).txt",
    "input-data.csv.txt",
    "input-data.csv"
]

file_path = None
for name in possible_names:
    if os.path.exists(name) and os.path.getsize(name) > 0:
        file_path = name
        break

# Fallback if no non-empty file was found
if file_path is None:
    for name in possible_names:
        if os.path.exists(name):
            file_path = name
            break

if file_path is None:
    print("\nError: Dataset file not found!")
    print("Please upload 'input-data.csv' using the upload cell.")
    raise SystemExit

try:
    # Check if file is empty before reading
    if os.path.getsize(file_path) == 0:
        print(f"\nError: The file '{file_path}' is completely empty (0 bytes)!")
        print("Please verify your file on your computer and re-upload.")
        raise SystemExit
        
    df = pd.read_csv(file_path)
    print(f"\nDataset loaded successfully from '{file_path}'!")
except pd.errors.EmptyDataError:
    print(f"\nError: '{file_path}' contains no columns or data to parse!")
    raise SystemExit
except FileNotFoundError:
    print("\nError: Dataset file not found!")
    raise SystemExit

# step-2: Display Dataset information
print("\nOriginal Dataset:")
print(df.head())
print("\nColumn Data Types:")
print(df.dtypes)

# step-3: Data Validation
print("\nData Validation")
print("-"*50)
# check duplicate column names
if not df.columns.is_unique:
  raise TypeError("All columns must contain numerical data!")
# check for missing values
if df.isnull().values.any():
  raise ValueError("Missing values detected in the dataset!")
# check for infinite values
if not np.isfinite(df.to_numpy()).all():
  raise ValueError("Infinite values detected in the dataset!")

print("Data Validation successful!")
print("All columns contain valid numerical data.")

# step-4: Feature Scaling
scaler = StandardScaler()
scaled_data = scaler.fit_transform(df)
print("\nFeature scaling completed!")

# step-5: Apply PCA
pca = PCA(n_components=0.95)
reduced_data = pca.fit_transform(scaled_data)
print("\nPCA applied successfully!")

# step-6: Display PCA results
print("-"*50)
print("Original number of features:", df.shape[1])
print("Reduced number of features:", reduced_data.shape[1])
print("\nExplained Variance Ratio:")
print(pca.explained_variance_ratio_)
print("\nCumulative Explained Variance:")
print(np.sum(pca.explained_variance_ratio_))
print("\nVariance Preserved:{:.2f}%".format(np.sum(pca.explained_variance_ratio_)*100))

# step-7: Create Transformed dataframe
columns = [f"Principal_component_{i+1}" for i in range(reduced_data.shape[1])]
reduced_df = pd.DataFrame(reduced_data, columns=columns)
print("\nTransformed Dataset:")
print(reduced_df.head())

# step-8: Save the output
reduced_df.to_csv("pca_output.csv", index=False)
print("\nTransformed dataset saved as pca_output.csv")
print("\nProgram executed successfully!")
