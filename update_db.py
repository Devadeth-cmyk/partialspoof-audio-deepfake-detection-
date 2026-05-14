import sqlite3

def update_database():
    conn = sqlite3.connect('database.db')
    cursor = conn.cursor()
    
    # Add new columns if they don't exist
    try:
        cursor.execute("ALTER TABLE detection_history ADD COLUMN details TEXT")
        print("Added 'details' column")
    except:
        print("'details' column already exists")
    
    try:
        cursor.execute("ALTER TABLE detection_history ADD COLUMN plot_path TEXT")
        print("Added 'plot_path' column")
    except:
        print("'plot_path' column already exists")
    
    conn.commit()
    conn.close()
    print("Database updated successfully!")

if __name__ == "__main__":
    update_database()