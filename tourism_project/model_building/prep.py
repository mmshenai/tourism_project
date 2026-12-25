import os
import pandas as pd
from sklearn.model_selection import train_test_split

def main():
    # Path settings
    data_dir = "tourism_project/data"
    input_path = os.path.join(data_dir, "tourism.csv")
    train_path = os.path.join(data_dir, "train.csv")
    test_path = os.path.join(data_dir, "test.csv")
    
    print(f"Loading dataset from {input_path}...")
    df = pd.read_csv(input_path)
    
    # Display initial columns
    print("Original columns:", df.columns.tolist())
    
    # Identify and drop unnecessary columns
    # We drop ID or name-based columns if they exist (commonly 'CustomerID', 'ID', etc.)
    cols_to_drop = [col for col in df.columns if col.lower() in ['customerid', 'id', 'unnamed: 0']]
    if cols_to_drop:
        print(f"Dropping unnecessary columns: {cols_to_drop}")
        df = df.drop(columns=cols_to_drop)
    
    # Splitting the data (80% train, 20% test)
    # We target 'ProdTaken' or general target identification, preserving the split architecture
    print("Splitting data into train and test sets...")
    train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)
    
    # Save the splits
    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)
    
    print(f"Saved train set to {train_path} ({len(train_df)} rows)")
    print(f"Saved test set to {test_path} ({len(test_df)} rows)")

if __name__ == '__main__':
    main()