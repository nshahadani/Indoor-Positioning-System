import sqlite3
import csv

# ─────────────────────────────────────────
# CONNECT TO YOUR EXISTING DATABASE
# ─────────────────────────────────────────
conn = sqlite3.connect("indoor_positioning.db")
cursor = conn.cursor()
print("✅ Connected to indoor_positioning.db")


# ─────────────────────────────────────────
# QUERY ALL 3960 READINGS
# ─────────────────────────────────────────
cursor.execute("""
    SELECT
        r.id            AS reading_id,
        rp.x            AS pos_x,
        rp.y            AS pos_y,
        ap.bssid        AS ap_bssid,
        ap.ssid         AS ap_name,
        ap.ap_x         AS ap_pos_x,
        ap.ap_y         AS ap_pos_y,
        r.rssi          AS rssi_dbm,
        r.timestamp     AS timestamp
    FROM rssi_readings r
    JOIN reference_points rp ON r.reference_point_id = rp.id
    JOIN access_points ap    ON r.ap_id = ap.id
    ORDER BY rp.x, rp.y, ap.ssid
""")

rows = cursor.fetchall()
columns = [
    "reading_id", "pos_x", "pos_y",
    "ap_bssid", "ap_name", "ap_pos_x", "ap_pos_y",
    "rssi_dbm", "timestamp"
]

print(f"✅ Total readings fetched: {len(rows)}")


# ─────────────────────────────────────────
# EXPORT TO CSV
# ─────────────────────────────────────────
csv_file = "ips_dataset.csv"

with open(csv_file, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(columns)   # header row
    writer.writerows(rows)     # all 3960 data rows

print(f"✅ Dataset saved as: {csv_file}")


# ─────────────────────────────────────────
# PRINT FIRST 10 ROWS AS PREVIEW
# ─────────────────────────────────────────
print("\n── First 10 Rows Preview ──")
print(f"{'pos_x':<8} {'pos_y':<8} {'ap_name':<8} {'rssi_dbm':<12} {'timestamp'}")
print("-" * 60)
for row in rows[:10]:
    print(f"{row[1]:<8} {row[2]:<8} {row[4]:<8} {str(row[7]):<12} {row[8]}")


# ─────────────────────────────────────────
# ALSO EXPORT AGGREGATED FINGERPRINT MAP
# (Mean RSSI per position per AP — useful for ML)
# ─────────────────────────────────────────
cursor.execute("""
    SELECT
        rp.x            AS pos_x,
        rp.y            AS pos_y,
        ap.ssid         AS ap_name,
        ROUND(AVG(r.rssi), 2)    AS mean_rssi,
        ROUND(MIN(r.rssi), 2)    AS min_rssi,
        ROUND(MAX(r.rssi), 2)    AS max_rssi,
        COUNT(*)                 AS sample_count
    FROM rssi_readings r
    JOIN reference_points rp ON r.reference_point_id = rp.id
    JOIN access_points ap    ON r.ap_id = ap.id
    GROUP BY rp.x, rp.y, ap.ssid
    ORDER BY rp.x, rp.y, ap.ssid
""")

fp_rows = cursor.fetchall()
fp_columns = ["pos_x", "pos_y", "ap_name", "mean_rssi", "min_rssi", "max_rssi", "sample_count"]

fp_file = "ips_fingerprint_map.csv"
with open(fp_file, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(fp_columns)
    writer.writerows(fp_rows)

print(f"\n✅ Fingerprint map saved as: {fp_file}")
print(f"   ({len(fp_rows)} rows — one per position per AP)")

print("\n── Fingerprint Map Preview (first 8 rows) ──")
print(f"{'pos_x':<8} {'pos_y':<8} {'ap_name':<8} {'mean_rssi':<12} {'samples'}")
print("-" * 50)
for row in fp_rows[:8]:
    print(f"{row[0]:<8} {row[1]:<8} {row[2]:<8} {str(row[3]):<12} {row[6]}")


conn.close()
print("\n✅ Done! Two CSV files created:")
print("   📄 ips_dataset.csv         → all 3960 raw readings")
print("   📄 ips_fingerprint_map.csv → aggregated mean RSSI per position")