from flask import Flask, render_template, request, jsonify, send_from_directory
import pickle
import os

app = Flask(__name__)


model_path = "complaint_model.pkl"
if os.path.exists(model_path):
    with open(model_path, "rb") as f:
        model = pickle.load(f)
else:
    model = None
    print("Warning: Model file not found. Please run train.py first.")


complaints = []


test_complaints = [
    {'id': 1, 'text': 'Large pothole on Main Street', 'category': 'Roads', 'priority': 'High', 'status': 'Pending'},
    {'id': 2, 'text': 'Broken streetlight on Oak Avenue', 'category': 'Lights', 'priority': 'Medium', 'status': 'Pending'},
    {'id': 3, 'text': 'Water leak near Park', 'category': 'Water', 'priority': 'High', 'status': 'Resolved'},
]
complaints.extend(test_complaints)

def determine_priority(text, category):
    text_lower = text.lower()
    high_priority_keywords = [
        "accident", "danger", "fire", "spark", "wire", "current", 
        "severe", "blocked", "heavy rain", "flood", "injury", "broken",
        "open", "leak", "burst", "urgent", "emergency"
    ]
    if any(keyword in text_lower for keyword in high_priority_keywords):
        return "High"
    return "Medium"

@app.route('/')
def index():
    return send_from_directory('.', 'index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if not model:
        return jsonify({'error': 'Model not loaded'}), 500
    
    data = request.get_json()
    text = data.get('text', '')
    
    if not text:
        return jsonify({'error': 'No text provided'}), 400
    

    category = model.predict([text])[0]
    

    priority = determine_priority(text, category)
    
    return jsonify({
        'category': category,
        'priority': priority
    })

@app.route('/submit', methods=['POST'])
def submit():
    data = request.get_json()
    text = data.get('text')
    category = data.get('category')
    priority = data.get('priority')
    
    if not text or not category or not priority:
        return jsonify({'error': 'Invalid data'}), 400
    

    max_id = max([c['id'] for c in complaints], default=0)
    complaint = {
        'id': max_id + 1,
        'text': text,
        'category': category,
        'priority': priority,
        'status': 'Pending'
    }
    complaints.append(complaint)
    print(f"Complaint submitted: {complaint}")
    print(f"Total complaints now: {len(complaints)}")
    
    return jsonify({'message': 'Complaint submitted successfully', 'id': complaint['id']})

@app.route('/admin')
def admin():
    return render_template('admin.html', complaints=complaints)

@app.route('/resolve/<int:id>', methods=['POST'])
def resolve(id):
    print(f"Attempting to resolve complaint ID: {id}")
    print(f"Current complaints: {complaints}")
    for c in complaints:
        if c['id'] == id:
            c['status'] = 'Resolved'
            print(f"Complaint {id} marked as resolved")
            return jsonify({'success': True, 'message': 'Complaint resolved successfully'})
    print(f"Complaint {id} not found")
    return jsonify({'error': 'Complaint not found', 'success': False}), 404

@app.route('/stats')
def stats():
    pending = sum(1 for c in complaints if c['status'] == 'Pending')
    resolved = sum(1 for c in complaints if c['status'] == 'Resolved')
    categories = {}
    priorities = {'High': 0, 'Medium': 0}
    
    for c in complaints:
        categories[c['category']] = categories.get(c['category'], 0) + 1
        priorities[c['priority']] = priorities.get(c['priority'], 0) + 1
    
    return jsonify({
        'total': len(complaints),
        'pending': pending,
        'resolved': resolved,
        'categories': categories,
        'priorities': priorities,
        'recent': sorted(complaints, key=lambda x: x['id'], reverse=True)[:5]
    })

@app.route('/dashboard')
def dashboard():
    return render_template('dashboard.html')

if __name__ == '__main__':
    app.run(debug=True)
