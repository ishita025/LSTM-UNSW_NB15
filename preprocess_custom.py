

# import pandas as pd
# import numpy as np
# from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder
# from sklearn.model_selection import train_test_split
# from imblearn.over_sampling import SMOTE

# def load_dataset(file_path):
#     """Load dataset from a CSV file."""
#     df = pd.read_csv(file_path)
#     df.columns = df.columns.str.strip()  # remove spaces
#     return df

# def clean_data(df):
#     """Handle missing values and clean the dataset."""
#     for col in df.select_dtypes(include=['float64', 'int64']).columns:
#         df[col] = df[col].fillna(df[col].median())
#     df.dropna(thresh=len(df.columns) - 2, inplace=True)
#     return df

# def normalize_data(df, columns, method='minmax'):
#     """Normalize specified columns in the dataset."""
#     if method == 'minmax':
#         scaler = MinMaxScaler()
#     elif method == 'standard':
#         scaler = StandardScaler()
#     else:
#         raise ValueError("Invalid normalization method. Choose 'minmax' or 'standard'.")
    
#     df[columns] = scaler.fit_transform(df[columns])
#     return df

# def encode_labels(df, target_column):
#     """Encode categorical labels into integers."""
#     le = LabelEncoder()
#     df[target_column] = le.fit_transform(df[target_column])
#     print("Label classes:", le.classes_)  # Debug: show label mapping
#     return df, le

# def split_data(df, target_column, test_size=0.2, random_state=42):
#     """Split the dataset into training and testing sets."""
#     X = df.drop(columns=[target_column])
#     y = df[target_column]
#     return train_test_split(X, y, test_size=test_size, random_state=random_state)

# def balance_data(X, y):
#     """Handle class imbalance using SMOTE."""
#     smote = SMOTE(random_state=42)
#     return smote.fit_resample(X, y)

# if __name__ == "__main__":
#     file_path = "data/wsn-ds.csv"
#     target_column = "Attack type"
    
#     df = load_dataset(file_path)
#     print(f"Dataset loaded with shape: {df.shape}")
#     print("Columns:", df.columns.tolist())

#     df = clean_data(df)
#     print(f"Dataset after cleaning: {df.shape}")

#     numerical_columns = [
#         'Dist_To_CH', 'ADV_S', 'ADV_R', 'JOIN_S', 'JOIN_R',
#         'SCH_S', 'SCH_R', 'Rank', 'DATA_S', 'DATA_R',
#         'Data_Sent_To_BS', 'dist_CH_To_BS', 'send_code', 'Expaned Energy'
#     ]  
#     df = normalize_data(df, numerical_columns)

#     # 🔹 Encode labels before splitting
#     df, label_encoder = encode_labels(df, target_column)

#     X_train, X_test, y_train, y_test = split_data(df, target_column)
#     print(f"Training set: {X_train.shape}, Test set: {X_test.shape}")

#     X_train_balanced, y_train_balanced = balance_data(X_train, y_train)
#     print(f"Balanced training set: {X_train_balanced.shape}, {y_train_balanced.shape}")

#     # 🔹 Convert to numpy arrays with proper dtypes
#     X_train_balanced = np.array(X_train_balanced, dtype=np.float32)
#     y_train_balanced = np.array(y_train_balanced, dtype=np.int32)
#     X_test = np.array(X_test, dtype=np.float32)
#     y_test = np.array(y_test, dtype=np.int32)

#     # Debug: check types
#     print("X_train dtype:", X_train_balanced.dtype, "y_train dtype:", y_train_balanced.dtype)



# preprocess_custom.py
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE

def load_dataset(file_path):
    """Load dataset from a CSV file."""
    df = pd.read_csv(file_path)
    df.columns = df.columns.str.strip()  # remove leading/trailing spaces
    return df

def clean_data(df):
    """Handle missing values and clean the dataset."""
    for col in df.select_dtypes(include=['float64', 'int64']).columns:
        df[col] = df[col].fillna(df[col].median())
    df.dropna(thresh=len(df.columns) - 2, inplace=True)
    return df

def normalize_data(df, columns, method='minmax'):
    """Normalize specified columns in the dataset."""
    if method == 'minmax':
        scaler = MinMaxScaler()
    elif method == 'standard':
        scaler = StandardScaler()
    else:
        raise ValueError("Invalid normalization method. Choose 'minmax' or 'standard'.")
    
    df[columns] = scaler.fit_transform(df[columns])
    return df

def encode_labels(df, target_column):
    """Encode categorical labels into integers."""
    le = LabelEncoder()
    df[target_column] = le.fit_transform(df[target_column])
    print("Label classes:", le.classes_)  # Debug: show label mapping
    return df, le

def split_data(df, target_column, test_size=0.2, random_state=42):
    """Split the dataset into training and testing sets."""
    X = df.drop(columns=[target_column])
    y = df[target_column]
    return train_test_split(X, y, test_size=test_size, random_state=random_state)

def balance_data(X, y):
    """Handle class imbalance using SMOTE."""
    smote = SMOTE(random_state=42)
    return smote.fit_resample(X, y)

if __name__ == "__main__":
    file_path = "data/UNSW_NB15_training-set.csv"
    target_column = "label"  # UNSW target column

    # -------------------------
    # Load & clean dataset
    # -------------------------
    df = load_dataset(file_path)
    print(f"Dataset loaded with shape: {df.shape}")
    print("Columns:", df.columns.tolist())

    df = clean_data(df)
    print(f"Dataset after cleaning: {df.shape}")

    # -------------------------
    # Encode target labels
    # -------------------------
    df, label_encoder = encode_labels(df, target_column)

    # -------------------------
    # Drop unnecessary string columns
    # -------------------------
    drop_cols = ['id', 'attack_cat', 'ct_srv_dst', 'ct_src_ltm']
    df = df.drop(columns=[c for c in drop_cols if c in df.columns])

    # -------------------------
    # Encode categorical features
    # -------------------------
    categorical_cols = ['proto', 'service', 'state', 'is_ftp_login', 
                        'ct_ftp_cmd', 'ct_flw_http_mthd', 'is_sm_ips_ports']
    for col in categorical_cols:
        if col in df.columns:
            le_col = LabelEncoder()
            df[col] = le_col.fit_transform(df[col])

    # -------------------------
    # Normalize numeric columns
    # -------------------------
    numerical_columns = [
        'dur','spkts','dpkts','sbytes','dbytes','rate','sttl','dttl',
        'sload','dload','sloss','dloss','sinpkt','dinpkt','sjit','djit',
        'swin','stcpb','dtcpb','dwin','tcprtt','synack','ackdat','smean',
        'dmean','trans_depth','response_body_len','ct_srv_src','ct_state_ttl',
        'ct_dst_ltm','ct_src_dport_ltm','ct_dst_sport_ltm','ct_dst_src_ltm'
    ]
    df = normalize_data(df, numerical_columns)

    # -------------------------
    # Split dataset
    # -------------------------
    X_train, X_test, y_train, y_test = split_data(df, target_column)
    print(f"Training set: {X_train.shape}, Test set: {X_test.shape}")

    # -------------------------
    # Balance training set (SMOTE requires numeric features only)
    # -------------------------
    X_train_balanced, y_train_balanced = balance_data(X_train, y_train)
    print(f"Balanced training set: {X_train_balanced.shape}, {y_train_balanced.shape}")

    # -------------------------
    # Convert to numpy arrays
    # -------------------------
    X_train_balanced = np.array(X_train_balanced, dtype=np.float32)
    y_train_balanced = np.array(y_train_balanced, dtype=np.int32)
    X_test = np.array(X_test, dtype=np.float32)
    y_test = np.array(y_test, dtype=np.int32)

    # Debug: check types
    print("X_train dtype:", X_train_balanced.dtype, "y_train dtype:", y_train_balanced.dtype)
