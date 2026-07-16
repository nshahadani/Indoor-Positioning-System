import pandas as pd
import numpy as np
from sklearn.neighbors import KNeighborsRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import math

# ─────────────────────────────────────────
# 1. LOAD THE FINGERPRINT MAP
# ─────────────────────────────────────────
df = pd.read_csv("ips_fingerprint_map.csv")
print("✅ Loaded fingerprint map")
print(f"   Shape: {df.shape}")
print(f"   Columns: {list(df.columns)}\n")


# ─────────────────────────────────────────
# 2. PIVOT — RESHAPE DATA FOR KNN
# Each row = one (x,y) position
# Each column = one AP's mean RSSI
# ─────────────────────────────────────────
# Pivot so columns become AP_1, AP_2, AP_3, AP_4
pivot = df.pivot_table(
    index=["pos_x", "pos_y"],
    columns="ap_name",
    values="mean_rssi"
).reset_index()

pivot.columns.name = None  # clean up column name
print("✅ Data pivoted successfully")
print(pivot.head(5).to_string(index=False))
print()


# ─────────────────────────────────────────
# 3. PREPARE FEATURES (X) AND LABELS (y)
# ─────────────────────────────────────────
ap_columns = [col for col in pivot.columns if col.startswith("AP_")]

X = pivot[ap_columns].values      # RSSI values → features
y = pivot[["pos_x", "pos_y"]].values   # coordinates → labels

print(f"✅ Features (X) shape: {X.shape}  → {len(ap_columns)} APs as input")
print(f"✅ Labels   (y) shape: {y.shape}  → (x, y) as output\n")


# ─────────────────────────────────────────
# 4. SPLIT INTO TRAIN & TEST
# ─────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"✅ Train set: {X_train.shape[0]} points")
print(f"✅ Test  set: {X_test.shape[0]} points\n")


# ─────────────────────────────────────────
# 5. TRAIN KNN MODEL
# ─────────────────────────────────────────
K = 3   # number of nearest neighbors — you can change this
knn = KNeighborsRegressor(n_neighbors=K, metric="euclidean")
knn.fit(X_train, y_train)
print(f"✅ KNN model trained with K={K}\n")


# ─────────────────────────────────────────
# 6. EVALUATE ON TEST SET
# ─────────────────────────────────────────
y_pred = knn.predict(X_test)

# Calculate error distance for each test point
errors = []
for actual, predicted in zip(y_test, y_pred):
    dist = math.sqrt(
        (actual[0] - predicted[0])**2 +
        (actual[1] - predicted[1])**2
    )
    errors.append(dist)

mean_error = np.mean(errors)
print("── Evaluation Results ──")
print(f"   Mean Position Error : {mean_error:.4f} meters")
print(f"   Max  Position Error : {max(errors):.4f} meters")
print(f"   Min  Position Error : {min(errors):.4f} meters\n")

print("── Sample Predictions vs Actual ──")
print(f"{'Actual (x,y)':<20} {'Predicted (x,y)':<20} {'Error (m)'}")
print("-" * 55)
for i in range(min(8, len(y_test))):
    actual    = y_test[i]
    predicted = y_pred[i]
    err       = errors[i]
    print(
        f"({actual[0]:.1f}, {actual[1]:.1f})         "
        f"({predicted[0]:.2f}, {predicted[1]:.2f})         "
        f"{err:.4f}m"
    )


# ─────────────────────────────────────────
# 7. TEST WITH A SIMULATED NEW RSSI SCAN
# (Simulates what happens at runtime on device)
# ─────────────────────────────────────────
print("\n── Live Positioning Test ──")

# Simulate a device at real position (5.0, 4.0)
# using the same RSSI formula from your database script
def simulate_rssi(ref_x, ref_y, ap_x, ap_y, noise=3.0):
    import random
    distance = math.sqrt((ref_x - ap_x)**2 + (ref_y - ap_y)**2)
    distance = max(distance, 0.1)
    rssi = -40 - 20 * math.log10(distance)
    rssi += random.gauss(0, noise)
    rssi = max(-100, min(-20, rssi))
    return round(rssi, 2)

# AP positions (must match what you used during data collection)
ROOM_WIDTH  = 10
ROOM_HEIGHT = 8
ap_positions = [
    (0.0,         0.0),
    (ROOM_WIDTH,  0.0),
    (0.0,         ROOM_HEIGHT),
    (ROOM_WIDTH,  ROOM_HEIGHT),
]

# The actual position we're testing at
real_x, real_y = 5.0, 4.0

# Generate one RSSI scan
new_scan = [
    simulate_rssi(real_x, real_y, ap[0], ap[1])
    for ap in ap_positions
]

print(f"   Real position       : ({real_x}, {real_y})")
print(f"   RSSI scan values    : {new_scan}")

# Predict position
predicted_pos = knn.predict([new_scan])[0]
error = math.sqrt(
    (real_x - predicted_pos[0])**2 +
    (real_y - predicted_pos[1])**2
)

print(f"   Predicted position  : ({predicted_pos[0]:.2f}, {predicted_pos[1]:.2f})")
print(f"   Positioning error   : {error:.4f} meters")


# ─────────────────────────────────────────
# 8. SAVE PREDICTIONS TO CSV
# ─────────────────────────────────────────
results_df = pd.DataFrame({
    "actual_x"   : y_test[:, 0],
    "actual_y"   : y_test[:, 1],
    "predicted_x": y_pred[:, 0],
    "predicted_y": y_pred[:, 1],
    "error_m"    : errors
})
results_df.to_csv("knn_results.csv", index=False)
print("\n✅ Prediction results saved to: knn_results.csv")
print("✅ Done!")