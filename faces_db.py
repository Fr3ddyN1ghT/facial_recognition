import sqlite3
import numpy as np

DB_PATH = "faces.db"

def init_db(db_path = DB_PATH):
    conn = sqlite3.connect(db_path)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS faces (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            encoding BLOB NOT NULL,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        )
        """
    )
    conn.commit()
    conn.close()
    

def add_face(name, encoding, db_path=DB_PATH):
    conn = sqlite3.connect(db_path)
    conn.execute(
        "INSERT INTO faces (name, encoding) VALUES (?, ?)",
        (name, encoding.astype(np.float64).tobytes())
    )
    conn.commit()
    conn.close()
    

def load_faces(db_path=DB_PATH):
    conn = sqlite3.connect(db_path)
    rows = conn.execute("SELECT name, encoding FROM faces").fetchall()
    conn.close()
    
    names = []
    encodings = []
    for name, blob in rows:
        encodings.append(np.frombuffer(blob, dtype=np.float64))
        names.append(name)
    return encodings, names

def delete_face(name, db_path=DB_PATH):
    conn = sqlite3.connect(db_path)
    conn.execute("DELETE FROM faces WHERE name = ?", (name,))
    conn.commit()
    conn.close()
    

def list_people(db_path=DB_PATH):
    conn = sqlite3.connect(db_path)
    rows = conn.execute("SELECT DISTINCT name FROM faces").fetchall()
    conn.close()
    return [r[0] for r in rows]