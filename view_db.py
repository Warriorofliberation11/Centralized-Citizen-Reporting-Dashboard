import sqlite3
import pandas as pd

DB_NAME = "complaints.db"

def view_data():
    try:
        conn = sqlite3.connect(DB_NAME)
        print(f"\nConnected to {DB_NAME}\n")
        
        # Get all tables
        cursor = conn.cursor()
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
        tables = cursor.fetchall()
        print("Tables:", [t[0] for t in tables])
        
        # Show complaints data
        print("\n--- Complaints Data ---")
        df = pd.read_sql_query("SELECT * FROM complaints", conn)
        if df.empty:
            print("No complaints found.")
        else:
            print(df.to_string(index=False))
            
        conn.close()
    except Exception as e:
        print(f"Error accessing database: {e}")
        print("Make sure you have run app.py at least once to initialize the database.")

if __name__ == "__main__":
    view_data()
