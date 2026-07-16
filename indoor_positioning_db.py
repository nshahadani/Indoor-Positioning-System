import sqlite3
import random
import math

# ─────────────────────────────────────────
# 1. CONNECT / CREATE DATABASE
# ─────────────────────────────────────────
conn = sqlite3.connect("indoor_positioning.db")
cursor = conn.cursor()
print("✅ Database created: indoor_positioning.db")


# ─────────────────────────────────────────
# 2. CREATE TABLES
# ─────────────────────────────────────────
cursor.executescript("""
    CREATE TABLE IF NOT EXISTS rooms (
        id          INTEGER PRIMARY KEY AUTOINCREMENT,
        name        TEXT,
        width_m     REAL,
        height_m    REAL
    );

    CREATE TABLE IF NOT EXISTS access_points (
        id      INTEGER PRIMARY KEY AUTOINCREMENT,
        bssid   TEXT UNIQUE NOT NULL,
        ssid    TEXT,
        ap_x    REAL,
        ap_y    REAL
    );

    CREATE TABLE IF NOT EXISTS reference_points (
        id      INTEGER PRIMARY KEY AUTOINCREMENT,
        room_id INTEGER REFERENCES rooms(id),
        x       REAL NOT NULL,
        y       REAL NOT NULL
    );

    CREATE TABLE IF NOT EXISTS rssi_readings (
        id                  INTEGER PRIMARY KEY AUTOINCREMENT,
        reference_point_id  INTEGER REFERENCES reference_points(id),
        ap_id               INTEGER REFERENCES access_points(id),
        rssi                REAL NOT NULL,
        timestamp           DATETIME DEFAULT CURRENT_TIMESTAMP
    );
""")
conn.commit()
print("✅ All tables created successfully")


# ─────────────────────────────────────────
# 3. SIMULATION SETTINGS — CHANGE THESE
# ─────────────────────────────────────────
ROOM_NAME   = "Lab Room"
ROOM_WIDTH  = 10   # meters (X axis)
ROOM_HEIGHT = 8    # meters (Y axis)
GRID_STEP   = 1    # unit interval between reference points
SAMPLES_PER_POINT = 10   # how many RSSI readings per reference point


# ─────────────────────────────────────────
# 4. INSERT ROOM
# ─────────────────────────────────────────
cursor.execute(
    "INSERT INTO rooms (name, width_m, height_m) VALUES (?, ?, ?)",
    (ROOM_NAME, ROOM_WIDTH, ROOM_HEIGHT)
)
room_id = cursor.lastrowid
conn.commit()
print(f"✅ Room inserted → ID: {room_id}  ({ROOM_WIDTH}m x {ROOM_HEIGHT}m)")


# ─────────────────────────────────────────
# 5. INSERT SIMULATED ACCESS POINTS
# ─────────────────────────────────────────
# Place APs at fixed corners/walls of your room
simulated_aps = [
    ("AA:BB:CC:DD:EE:01", "AP_1", 0.0,          0.0),
    ("AA:BB:CC:DD:EE:02", "AP_2", ROOM_WIDTH,    0.0),
    ("AA:BB:CC:DD:EE:03", "AP_3", 0.0,           ROOM_HEIGHT),
    ("AA:BB:CC:DD:EE:04", "AP_4", ROOM_WIDTH,    ROOM_HEIGHT),
]

ap_ids = []
for bssid, ssid, ap_x, ap_y in simulated_aps:
    cursor.execute(
        "INSERT OR IGNORE INTO access_points (bssid, ssid, ap_x, ap_y) VALUES (?, ?, ?, ?)",
        (bssid, ssid, ap_x, ap_y)
    )
    cursor.execute("SELECT id, ap_x, ap_y FROM access_points WHERE bssid = ?", (bssid,))
    row = cursor.fetchone()
    ap_ids.append(row)   # (id, ap_x, ap_y)

conn.commit()
print(f"✅ {len(ap_ids)} Access Points inserted")


# ─────────────────────────────────────────
# 6. SIMULATE RSSI USING DISTANCE
# ─────────────────────────────────────────
def simulate_rssi(ref_x, ref_y, ap_x, ap_y, noise=3.0):
    """
    Simple path-loss model:
    RSSI = -40 - 20 * log10(distance)  +  small random noise
    Returns a realistic dBm value like -55, -72, etc.
    """
    distance = math.sqrt((ref_x - ap_x)**2 + (ref_y - ap_y)**2)
    distance = max(distance, 0.1)   # avoid log(0)
    rssi = -40 - 20 * math.log10(distance)
    rssi += random.gauss(0, noise)  # add noise
    rssi = max(-100, min(-20, rssi)) # clamp between -100 and -20 dBm
    return round(rssi, 2)


# ─────────────────────────────────────────
# 7. GENERATE GRID & INSERT READINGS
# ─────────────────────────────────────────
x = 0.0
total_points = 0

while x <= ROOM_WIDTH:
    y = 0.0
    while y <= ROOM_HEIGHT:

        # Insert reference point
        cursor.execute(
            "INSERT INTO reference_points (room_id, x, y) VALUES (?, ?, ?)",
            (room_id, x, y)
        )
        rp_id = cursor.lastrowid

        # For each AP, insert SAMPLES_PER_POINT RSSI readings
        for (ap_id, ap_x, ap_y) in ap_ids:
            for _ in range(SAMPLES_PER_POINT):
                rssi_val = simulate_rssi(x, y, ap_x, ap_y)
                cursor.execute(
                    "INSERT INTO rssi_readings (reference_point_id, ap_id, rssi) VALUES (?, ?, ?)",
                    (rp_id, ap_id, rssi_val)
                )

        total_points += 1
        y = round(y + GRID_STEP, 4)
    x = round(x + GRID_STEP, 4)

conn.commit()
print(f"✅ Grid generated → {total_points} reference points")
print(f"✅ Total RSSI readings: {total_points * len(ap_ids) * SAMPLES_PER_POINT}")


# ─────────────────────────────────────────
# 8. VERIFY — PRINT SAMPLE DATA
# ─────────────────────────────────────────
print("\n── Sample Reference Points ──")
cursor.execute("SELECT id, x, y FROM reference_points LIMIT 5")
for row in cursor.fetchall():
    print(f"  Point ID={row[0]}  x={row[1]}  y={row[2]}")

print("\n── Sample RSSI Readings ──")
cursor.execute("""
    SELECT rp.x, rp.y, ap.ssid, r.rssi
    FROM rssi_readings r
    JOIN reference_points rp ON r.reference_point_id = rp.id
    JOIN access_points ap    ON r.ap_id = ap.id
    LIMIT 8
""")
for row in cursor.fetchall():
    print(f"  ({row[0]}, {row[1]})  →  {row[2]}  :  {row[3]} dBm")


# ─────────────────────────────────────────
# 9. CLOSE CONNECTION
# ─────────────────────────────────────────
conn.close()
print("\n✅ Done! Database saved as indoor_positioning.db")
