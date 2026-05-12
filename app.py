from flask import Flask, render_template, request, jsonify, send_from_directory, session, redirect, url_for
import pickle
import os
import sqlite3
import base64
from PIL import Image
import io
import torch
from transformers import CLIPProcessor, CLIPModel

app = Flask(__name__)
app.secret_key = 'civicsense_secret_key_utopia' 
DB_NAME = "complaints.db"
UPLOAD_FOLDER = 'static/uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# --- Initialize CLIP Model ---
print("Loading CLIP Model... This may take a moment.")
try:
    clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
    clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    print("CLIP Model Loaded Successfully.")
except Exception as e:
    print(f"Error loading CLIP: {e}")
    clip_model = None
    clip_processor = None

def init_db():
    with sqlite3.connect(DB_NAME) as conn:
        cursor = conn.cursor()
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS complaints (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                text TEXT,
                phone TEXT,
                category TEXT NOT NULL,
                priority TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'Pending',
                image_path TEXT,
                latitude REAL,
                longitude REAL
            )
        ''')
        
        cursor.execute("PRAGMA table_info(complaints)")
        columns = [info[1] for info in cursor.fetchall()]
        if 'phone' not in columns:
            print("Migrating database: Adding phone column")
            cursor.execute('ALTER TABLE complaints ADD COLUMN phone TEXT')
            
        if 'image_path' not in columns:
            print("Migrating database: Adding image_path column")
            cursor.execute('ALTER TABLE complaints ADD COLUMN image_path TEXT')
            
        if 'latitude' not in columns:
            print("Migrating database: Adding latitude column")
            cursor.execute('ALTER TABLE complaints ADD COLUMN latitude REAL')
            
        if 'longitude' not in columns:
            print("Migrating database: Adding longitude column")
            cursor.execute('ALTER TABLE complaints ADD COLUMN longitude REAL')

            
        cursor.execute('SELECT count(*) FROM complaints')
        if cursor.fetchone()[0] == 0:
            test_complaints = [
                ('Large pothole on Main Street', 'Roads', 'High', 'Pending', None),
                ('Broken streetlight on Oak Avenue', 'Lights', 'Medium', 'Pending', None),
                ('Water leak near Park', 'Water', 'High', 'Resolved', None),
            ]
            cursor.executemany('INSERT INTO complaints (text, category, priority, status, image_path) VALUES (?, ?, ?, ?, ?)', test_complaints)
            conn.commit()

init_db()

model_path = "complaint_model.pkl"
if os.path.exists(model_path):
    with open(model_path, "rb") as f:
        model = pickle.load(f)
else:
    model = None
    print("Warning: Model file not found. Please run train.py first or rely on Vision API.")

def get_db_connection():
    conn = sqlite3.connect(DB_NAME)
    conn.row_factory = sqlite3.Row
    return conn

def determine_priority(text, category):
    text_lower = text.lower() if text else ""
    high_priority_keywords = [
        "accident", "danger", "fire", "spark", "wire", "current", 
        "severe", "blocked", "heavy rain", "flood", "injury", "broken",
        "open", "leak", "burst", "urgent", "emergency", "crash", "collapse",
        "stuck", "jam", "dead"
    ]
    
    if category == "Road Accident":
        return "High"
    if category == "Electricity":
        return "High"
    
    if any(keyword in text_lower for keyword in high_priority_keywords):
        return "High"
    return "Medium"

def classify_image_with_clip(image_content):
    if not clip_model or not clip_processor:
        return None, "Others", 0.0

    try:
        image = Image.open(io.BytesIO(image_content))

        candidates = [
            "a clean normal road with no damage",            # No Issue
            "a photo of a pothole or damaged broken road",   # Potholes
            "a photo of garbage or trash on street",         # Garbage
            "a flooded street with water logging",           # Water Logging
            "a broken or non working street light",          # Street Light
            "a road accident or vehicle crash",              # Accident
            "heavy traffic jam on road",                     # Traffic
            "electric sparks or broken electric wire",       # Electricity
            "water leaking from pipe on street",             # Water Supply
            "a random irrelevant image or selfie"            # Others
        ]

        index_to_category = {
            0: "No Issue",   
            1: "Potholes",
            2: "Garbage",
            3: "Water Logging",
            4: "Street Light",
            5: "Road Accident",
            6: "Traffic Jam",
            7: "Electricity",
            8: "Water Supply",
            9: "Others"
        }

        inputs = clip_processor(text=candidates, images=image, return_tensors="pt", padding=True)

        with torch.no_grad():
            outputs = clip_model(**inputs)

        probs = outputs.logits_per_image.softmax(dim=1)

        top_prob, top_idx = probs[0].topk(1)
        top_idx = top_idx.item()
        top_prob = top_prob.item()

        detected_label = candidates[top_idx]
        category = index_to_category[top_idx]

        print(f"CLIP Prediction: {category} ({top_prob:.2f})")

        if top_prob < 0.55:
            return detected_label, "Others", top_prob

        if category == "No Issue":
            return detected_label, "Others", top_prob

        return detected_label, category, top_prob

    except Exception as e:
        print(f"CLIP Error: {e}")
        return None, "Others", 0.0

@app.route('/')
def index():
    return send_from_directory('.', 'index.html')

@app.route('/submit', methods=['POST'])
def submit():
    data = request.get_json()
    text = data.get('text', '')
    phone = data.get('phone', '')
    image_data = data.get('image')
    
    if not phone:
         return jsonify({'error': 'Phone number is mandatory.'}), 400
         
    if not image_data:
         return jsonify({'error': 'No image provided. Live photo is mandatory.'}), 400

    image_path = None
    category = "Others"
    priority = "Medium"
    latitude = data.get('latitude')
    longitude = data.get('longitude')
    
    try:
        if ',' in image_data:
             image_data = image_data.split(',')[1]
        
        image_content = base64.b64decode(image_data)
        
        detected_label, clip_category, confidence = classify_image_with_clip(image_content)
        
        print(f"CLIP Result: {detected_label} -> {clip_category} ({confidence:.2f})")
        
        if clip_category == "Others":
            return jsonify({
                'error': f'Invalid Image: The photo does not appear to indicate a civic issue. AI identified: "{detected_label}" ({int(confidence*100)}% confidence).'
            }), 400
            
        category = clip_category
        
        if text and model:
            text_category = model.predict([text])[0]
            print(f"Image Category: {clip_category}, Text Category: {text_category}")
            
            def normalize_cat(c):
                return c.lower().rstrip('s')
            
            if normalize_cat(text_category) != normalize_cat(clip_category):
                return jsonify({
                    'error': f'Mismatch: Description says "{text_category}", but AI detected "{clip_category}" (matched "{detected_label}").'
                }), 400

        if any(danger in detected_label for danger in ['broken', 'flooded', 'accident', 'fire', 'heavy']):
            priority = "High"
            
        text_priority = determine_priority(text, category)
        if text_priority == "High":
            priority = "High"

        filename = f"complaint_{len(text)}_{os.urandom(4).hex()}.jpg"
        save_path = os.path.join(UPLOAD_FOLDER, filename)
        with open(save_path, "wb") as f:
            f.write(image_content)
        image_path = f"uploads/{filename}"

    except Exception as e:
        print(f"Error processing image: {e}")
        return jsonify({'error': 'Image processing failed (CLIP).'}), 500

    with get_db_connection() as conn:
        cursor = conn.cursor()
        cursor.execute(
            'INSERT INTO complaints (text, phone, category, priority, status, image_path, latitude, longitude) VALUES (?, ?, ?, ?, ?, ?, ?, ?)',
            (text, phone, category, priority, 'Pending', image_path, latitude, longitude)
        )
        conn.commit()
        complaint_id = cursor.lastrowid
        
        cursor.execute('SELECT count(*) FROM complaints')
        count = cursor.fetchone()[0]

    print(f"Complaint submitted: ID {complaint_id}")
    
    return jsonify({
        'message': 'Complaint submitted successfully', 
        'id': complaint_id,
        'category': category,
        'priority': priority
    })

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        password = request.form.get('password')
        if password == 'utopia':
            session['logged_in'] = True
            return redirect(url_for('admin'))
        else:
            return render_template('login.html', error="Invalid Password")
    return render_template('login.html')

@app.route('/logout')
def logout():
    session.pop('logged_in', None)
    return redirect(url_for('index'))

@app.route('/admin')
def admin():
    if not session.get('logged_in'):
        return redirect(url_for('login'))
        
    with get_db_connection() as conn:
        complaints_data = conn.execute('SELECT id, text, phone, category, priority, status, image_path, latitude, longitude FROM complaints').fetchall()
        
    all_complaints = [dict(row) for row in complaints_data]
    
    priority_map = {"High": 1, "Medium": 2, "Low": 3}
    
    pending_complaints = [c for c in all_complaints if c['status'] == 'Pending']
    resolved_complaints = [c for c in all_complaints if c['status'] == 'Resolved']
    
    pending_complaints.sort(key=lambda x: (priority_map.get(x['priority'], 2), -x['id']))
    
    resolved_complaints.sort(key=lambda x: -x['id'])
    
    return render_template('admin.html', pending_complaints=pending_complaints, resolved_complaints=resolved_complaints)

@app.route('/resolve/<int:id>', methods=['POST'])
def resolve(id):
    print(f"Attempting to resolve complaint ID: {id}")
    with get_db_connection() as conn:
        cursor = conn.cursor()
        cursor.execute('SELECT * FROM complaints WHERE id = ?', (id,))
        complaint = cursor.fetchone()
        
        if complaint:
            cursor.execute("UPDATE complaints SET status = 'Resolved' WHERE id = ?", (id,))
            conn.commit()
            print(f"Complaint {id} marked as resolved")
            return jsonify({'success': True, 'message': 'Complaint resolved successfully'})
            
    print(f"Complaint {id} not found")
    return jsonify({'error': 'Complaint not found', 'success': False}), 404

@app.route('/delete/<int:id>', methods=['POST'])
def delete_complaint(id):
    print(f"Attempting to delete complaint ID: {id}")
    with get_db_connection() as conn:
        cursor = conn.cursor()
        cursor.execute('DELETE FROM complaints WHERE id = ?', (id,))
        conn.commit()
        
        if cursor.rowcount > 0:
            print(f"Complaint {id} deleted")
            return jsonify({'success': True, 'message': 'Complaint deleted successfully'})
            
    print(f"Complaint {id} not found or could not be deleted")
    return jsonify({'error': 'Complaint not found', 'success': False}), 404

@app.route('/stats')
def stats():
    with get_db_connection() as conn:
        complaints = conn.execute('SELECT * FROM complaints').fetchall()
        
    pending = sum(1 for c in complaints if c['status'] == 'Pending')
    resolved = sum(1 for c in complaints if c['status'] == 'Resolved')
    categories = {}
    priorities = {'High': 0, 'Medium': 0}
    
    for c in complaints:
        categories[c['category']] = categories.get(c['category'], 0) + 1
        priorities[c['priority']] = priorities.get(c['priority'], 0) + 1
    
    recent = sorted([dict(c) for c in complaints], key=lambda x: x['id'], reverse=True)[:5]
    
    return jsonify({
        'total': len(complaints),
        'pending': pending,
        'resolved': resolved,
        'categories': categories,
        'priorities': priorities,
        'recent': recent
    })

@app.route('/dashboard')
def dashboard():
    return render_template('dashboard.html')

if __name__ == '__main__':
    app.run(debug=True)
