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
app.secret_key = 'civicsense_secret_key_utopia' # Change in production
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
        
        # Check if phone column exists (migration)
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

            
        # Check if empty, if so add test data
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
    """
    Uses OpenAI CLIP for Zero-Shot Classification.
    Returns: (Detailed Label, Mapped Category, Confidence Score)
    """
    if not clip_model or not clip_processor:
        print("CLIP model not loaded.")
        return None, "Others", 0.0

    try:
        image = Image.open(io.BytesIO(image_content))
        
        # Define prompts
        candidates = [
            "a photo of a car accident or crash",  # Road Accident
            "a photo of heavy traffic jam or congestion", # Traffic Jam
            "a photo of a pothole or broken road", # Potholes
            "a photo of garbage or trash pile",    # Garbage
            "a photo of flooded street or water logging", # Water Logging
            "a photo of a broken streetlight",     # Street Light
            "a photo of electrical sparks or broken wire", # Electricity
            "a photo of leaking water pipe",       # Water Supply
            "a photo of a dirty unsanitary room",  # Sanitation (others)
            "a selfie or close up of a face",      # Others (Invalid)
            "a screenshot of a computer screen",   # Others (Invalid)
            "a random blurred image"               # Others (Invalid)
        ]
        
        # Map indices to Categories
        index_to_category = {
            0: "Road Accident",
            1: "Traffic Jam",
            2: "Potholes",
            3: "Garbage",
            4: "Water Logging",
            5: "Street Light",
            6: "Electricity",
            7: "Water Supply",
            8: "Sanitation",
            9: "Others", # Selfie
            10: "Others", # Screen
            11: "Others"  # Random
        }

        inputs = clip_processor(text=candidates, images=image, return_tensors="pt", padding=True)
        
        with torch.no_grad():
            outputs = clip_model(**inputs)
        
        logits_per_image = outputs.logits_per_image  # this is the image-text similarity score
        probs = logits_per_image.softmax(dim=1)  # we can take the softmax to get the label probabilities
        
        # Get top prediction
        top_prob, top_idx = probs[0].topk(1)
        top_idx = top_idx.item()
        top_prob = top_prob.item()
        
        detected_label = candidates[top_idx]
        category = index_to_category[top_idx]
        
        print(f"CLIP Prediction: '{detected_label}' ({category}) with confidence {top_prob:.2f}")
        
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
        
        # 1. Analyze Image with CLIP
        detected_label, clip_category, confidence = classify_image_with_clip(image_content)
        
        print(f"CLIP Result: {detected_label} -> {clip_category} ({confidence:.2f})")
        
        # 2. Fake/Relevance Check
        if clip_category == "Others":
            return jsonify({
                'error': f'Invalid Image: The photo does not appear to indicate a civic issue. AI identified: "{detected_label}" ({int(confidence*100)}% confidence).'
            }), 400
            
        category = clip_category
        
        # 3. Text vs Image Match Check (if text is provided)
        if text and model:
            text_category = model.predict([text])[0]
            print(f"Image Category: {clip_category}, Text Category: {text_category}")
            
            # Normalize for comparison (handle singular/plural mismatch like Road vs Roads)
            def normalize_cat(c):
                return c.lower().rstrip('s')
            
            if normalize_cat(text_category) != normalize_cat(clip_category):
                return jsonify({
                    'error': f'Mismatch: Description says "{text_category}", but AI detected "{clip_category}" (matched "{detected_label}").'
                }), 400

        # Boost priority based on keywords in detailed label
        if any(danger in detected_label for danger in ['broken', 'flooded', 'accident', 'fire', 'heavy']):
            priority = "High"
            
        # Determine priority based on text if High
        text_priority = determine_priority(text, category)
        if text_priority == "High":
            priority = "High"

        # Save Image only after validation passes
        filename = f"complaint_{len(text)}_{os.urandom(4).hex()}.jpg"
        save_path = os.path.join(UPLOAD_FOLDER, filename)
        with open(save_path, "wb") as f:
            f.write(image_content)
        image_path = f"uploads/{filename}"

    except Exception as e:
        print(f"Error processing image: {e}")
        return jsonify({'error': 'Image processing failed (CLIP).'}), 500

    # Save to DB
    with get_db_connection() as conn:
        cursor = conn.cursor()
        cursor.execute(
            'INSERT INTO complaints (text, phone, category, priority, status, image_path, latitude, longitude) VALUES (?, ?, ?, ?, ?, ?, ?, ?)',
            (text, phone, category, priority, 'Pending', image_path, latitude, longitude)
        )
        conn.commit()
        complaint_id = cursor.lastrowid
        
        # Get count for logging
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
        # Fetch all complaints
        complaints_data = conn.execute('SELECT id, text, phone, category, priority, status, image_path, latitude, longitude FROM complaints').fetchall()
        
    # Convert to list of dicts for manipulation
    all_complaints = [dict(row) for row in complaints_data]
    
    # Priority Mapping for Sorting
    priority_map = {"High": 1, "Medium": 2, "Low": 3}
    
    # Separation
    pending_complaints = [c for c in all_complaints if c['status'] == 'Pending']
    resolved_complaints = [c for c in all_complaints if c['status'] == 'Resolved']
    
    # Sorting Pending: Priority, then ID (Newest First)
    pending_complaints.sort(key=lambda x: (priority_map.get(x['priority'], 2), -x['id']))
    
    # Sorting Resolved: ID (Newest First)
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
    
    # Sort for recent: convert Row items to dicts for sorting if needed, or query with ORDER BY
    # But to match previous logic exactly (sort by id desc):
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
