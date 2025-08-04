import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential, load_model # type: ignore
from tensorflow.keras.layers import LSTM, Dense # type: ignore
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping # type: ignore

# Load data
df = pd.read_csv('academic_enrollment_dataset.csv')
# Convert Semester to numeric dates
df['Month'] = df['Semester'].map({'Fall': 9, 'Spring': 1, 'Summer': 5})
df['Date'] = pd.to_datetime(df['Year'].astype(str) + '-' + df['Month'].astype(str) + '-01') # Assumes semester start months
df.drop('Month', axis=1, inplace=True)

# Keep original semester labels for features
df['Semester'] = df['Semester'].map({'Fall': 0, 'Spring': 1, 'Summer': 2})  # Assumes semester start months

# Function to create sequences for LSTM
def create_dataset(data, n_steps):
    X, y = [], []
    for i in range(len(data)-n_steps):
        X.append(data[i:i+n_steps])
        y.append(data[i+n_steps])
    return np.array(X), np.array(y)

# --- Step 1: Forecast Features using Univariate LSTMs ---
features_to_forecast = ['Mean_Age', 'Male_Count', 'Female_Count', 'Graduation_Rate', 'Employment_Rate']
forecasted_features = {}

for feature in features_to_forecast:
    # Prepare data
    data = df[[feature]].values
    scaler = MinMaxScaler()
    data_scaled = scaler.fit_transform(data)
    
    # Split data (last 5 years for testing)
    train_size = len(df) - 20  # Adjust based on data frequency
    train, test = data_scaled[:train_size], data_scaled[train_size:]
    
    # Create sequences
    n_steps = 3
    X_train, y_train = create_dataset(train, n_steps)
    X_test, y_test = create_dataset(test, n_steps)
    
    # Build model
    model = Sequential([
        LSTM(50, activation='relu', input_shape=(n_steps, 1)),
        Dense(1)
    ])
    model.compile(optimizer='adam', loss='mse')
    
    # Callbacks
    checkpoint = ModelCheckpoint(f'best_{feature}_model.keras', monitor='val_loss', save_best_only=True)
    early_stop = EarlyStopping(patience=10)
    
    # Train
    history = model.fit(
        X_train, y_train,
        epochs=100,
        validation_data=(X_test, y_test),
        callbacks=[checkpoint, early_stop],
        verbose=0
    )
    
    # Forecast future values (up to Spring 2030)
    n_future = 20  # Adjust based on required periods
    future = []
    current_batch = data_scaled[-n_steps:].reshape(1, n_steps, 1)
    
    for _ in range(n_future):
        next_pred = model.predict(current_batch)[0]
        future.append(next_pred)
        current_batch = np.append(current_batch[:,1:,:], [[next_pred]], axis=1)
    
    future = scaler.inverse_transform(np.array(future).reshape(-1,1))
    
    # Store test predictions and actuals
    test_pred = model.predict(X_test)
    test_pred = scaler.inverse_transform(test_pred)
    test_actual = scaler.inverse_transform(y_test.reshape(-1, 1))
    
    forecasted_features[feature] = {
        'future': future.flatten(),
        'test_pred': test_pred.flatten(),
        'test_actual': test_actual.flatten()
    }

# --- Plot Forecasts vs Actuals for Each Feature ---
for feature in features_to_forecast:
    plt.figure(figsize=(15, 6))
    
    # Historical data
    plt.plot(df[feature], label='Historical Data', color='blue')
    
    # Test predictions vs actuals
    test_actual = forecasted_features[feature]['test_actual']
    test_pred = forecasted_features[feature]['test_pred']
    test_index = range(len(df)-len(test_actual), len(df))
    plt.plot(test_index, test_actual, label='Actual (Test)', color='green')
    plt.plot(test_index, test_pred, label='Predicted (Test)', linestyle='--', color='red')
    
    # Future forecasts
    future = forecasted_features[feature]['future']
    future_index = range(len(df), len(df) + len(future))
    plt.plot(future_index, future, label='Future Forecast', color='purple')
    
    plt.title(f'{feature} Forecast vs Actuals')
    plt.xlabel('Time Index')
    plt.ylabel(feature)
    plt.legend()
    plt.show()

# --- Step 2: Train Multivariate LSTM for Enrolled_Students ---
# Prepare data
target = 'Enrolled_Students'
features = ['Semester', 'Mean_Age', 'Male_Count', 'Female_Count', 'Graduation_Rate', 'Employment_Rate']

# Encode Semester (Fall=0, Spring=1, Summer=2)
df['Semester'] = df['Semester'].map({'Fall':0, 'Spring':1, 'Summer':2})

# Scale data
scaler_X = MinMaxScaler()
scaler_y = MinMaxScaler()

X = scaler_X.fit_transform(df[features])
y = scaler_y.fit_transform(df[[target]])

# Create sequences
n_steps = 4
X_seq, y_seq = [], []
for i in range(len(X)-n_steps):
    X_seq.append(X[i:i+n_steps])
    y_seq.append(y[i+n_steps])
X_seq, y_seq = np.array(X_seq), np.array(y_seq)

# Split data
train_size = int(0.8 * len(X_seq))
X_train, X_test = X_seq[:train_size], X_seq[train_size:]
y_train, y_test = y_seq[:train_size], y_seq[train_size:]

# Build model
model = Sequential([
    LSTM(100, activation='relu', return_sequences=True, input_shape=(n_steps, len(features))),
    LSTM(50, activation='relu'),
    Dense(1)
])
model.compile(optimizer='adam', loss='mse')

# Callbacks
checkpoint = ModelCheckpoint(
    'bestModel.keras',  # Filepath to save the model
    monitor='val_loss',  # Metric to monitor
    save_best_only=True, # Save only the best model
    mode='min'           # Minimize the monitored metric
)
early_stop = EarlyStopping(patience=10)

# Train the model
history = model.fit(
    X_train, y_train,
    epochs=200,
    validation_data=(X_test, y_test),
    callbacks=[checkpoint, early_stop],
    verbose=0
)

best_model = load_model('bestModel.keras')

# Predictions
train_pred = scaler_y.inverse_transform(best_model.predict(X_train))
test_pred = scaler_y.inverse_transform(best_model.predict(X_test))
y_train_actual = scaler_y.inverse_transform(y_train)
y_test_actual = scaler_y.inverse_transform(y_test)

# --- Step 3: Generate Future Predictions ---
# Create future dataframe
future_dates = pd.date_range(start='2025-01-01', end='2030-04-01', freq='QS')
n_periods = len(future_dates)

# Prepare future features
future_df = pd.DataFrame({
    'Semester': [0 if 'Fall' in d.strftime('%b') else 1 if 'Spring' in d.strftime('%b') else 2 for d in future_dates],
    'Mean_Age': forecasted_features['Mean_Age'][:n_periods],
    'Male_Count': forecasted_features['Male_Count'][:n_periods],
    'Female_Count': forecasted_features['Female_Count'][:n_periods],
    'Graduation_Rate': forecasted_features['Graduation_Rate'][:n_periods],
    'Employment_Rate': forecasted_features['Employment_Rate'][:n_periods]
})

# Scale features
future_X = scaler_X.transform(future_df)

# Create sequences for prediction
future_sequences = []
for i in range(len(future_X)-n_steps+1):
    future_sequences.append(future_X[i:i+n_steps])
future_sequences = np.array(future_sequences)

# Predict enrollment
future_enrollment = scaler_y.inverse_transform(best_model.predict(future_sequences))

# --- Plot Results ---
plt.figure(figsize=(15,6))

# Training data predictions
plt.plot(y_train_actual, label='Actual (Train)', color='blue')
plt.plot(train_pred, label='Predicted (Train)', linestyle='--', color='cyan')

# Test data predictions
test_index = range(len(y_train_actual), len(y_train_actual)+len(y_test_actual))
plt.plot(test_index, y_test_actual, label='Actual (Test)', color='green')
plt.plot(test_index, test_pred, label='Predicted (Test)', linestyle='--', color='lime')

# Future predictions
future_index = range(len(df), len(df)+len(future_enrollment))
plt.plot(future_index, future_enrollment, label='Future Forecast', color='red')

plt.title('Enrolled Students Forecast')
plt.xlabel('Time Period')
plt.ylabel('Students')
plt.legend()
plt.show()