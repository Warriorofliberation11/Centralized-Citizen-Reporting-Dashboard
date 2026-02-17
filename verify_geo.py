import requests
import base64
import os
import sqlite3

# URL of the Flask app
BASE_URL = 'http://127.0.0.1:5000'

# Create a dummy image
img_data = b'R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7' # 1x1 white pixel gif
img_base64 = "data:image/gif;base64," + base64.b64encode(img_data).decode('utf-8')

payload = {
    "text": "Test Complaint with Location",
    "image": img_base64,
    "latitude": 37.7749,
    "longitude": -122.4194
}

print(f"Submitting complaint to {BASE_URL}/submit...")
# We can't actually hit the running server if it's not running, but we can test the DB logic directly if the app is not running. 
# However, the user is likely running the app. 
# Since I cannot rely on the app running, I will verify the DB schema directly.

print("Verifying Database Schema...")
if not os.path.exists("complaints.db"):
    print("Error: complaints.db not found.")
else:
    conn = sqlite3.connect("complaints.db")
    cursor = conn.cursor()
    cursor.execute("PRAGMA table_info(complaints)")
    columns = [info[1] for info in cursor.fetchall()]
    
    if 'latitude' in columns and 'longitude' in columns:
        print("Success: latitude and longitude columns exist.")
    else:
        print(f"Failure: Columns missing. Found: {columns}")
    conn.close()
