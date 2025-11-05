
# main.py
from flask import Flask, render_template, request, jsonify
import base64
import io
import os
from enhanced_gan_detector import VGGGramNetDetector
from gan_image_generator import SimpleStyleGANGenerator

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Initialize components
print("🚀 Initializing Deepfake Detection System...")
try:
    # Load the trained model
    detector = VGGGramNetDetector(model_path='trained_models/best_vgg_gramnet.pth')
    generator = SimpleStyleGANGenerator()
    print("✅ All components initialized!")
    print("🎯 Using TRAINED model for accurate detection!")
except Exception as e:
    print(f"❌ Initialization failed: {e}")
    print("🔄 Falling back to pre-trained model...")
    detector = VGGGramNetDetector()  # Fallback to pre-trained
    generator = SimpleStyleGANGenerator()


@app.route('/')
def index():
    return render_template('gan_index.html')


@app.route('/analyze', methods=['POST'])
def analyze_image():
    if not detector:
        return jsonify({'success': False, 'error': 'Detector not initialized'})

    if 'file' not in request.files:
        return jsonify({'success': False, 'error': 'No file uploaded'})

    file = request.files['file']
    if file.filename == '':
        return jsonify({'success': False, 'error': 'No file selected'})

    # Validate file type
    allowed_extensions = {'png', 'jpg', 'jpeg', 'gif'}
    if not '.' in file.filename or file.filename.rsplit('.', 1)[1].lower() not in allowed_extensions:
        return jsonify({'success': False, 'error': 'Invalid file type. Please upload PNG, JPG, or GIF.'})

    # Save file temporarily
    import random
    filename = f"temp_{random.randint(1000, 9999)}_{file.filename}"
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)

    try:
        file.save(filepath)
        print(f"🔍 Analyzing image: {filename}")

        # Perform detection
        result = detector.analyze_image(filepath)

        # If image is real, generate fake faces
        if result.get('success') and result.get('final_prediction') == 'Real':
            print("🔄 Real image detected - generating fake faces...")
            from PIL import Image
            original_image = Image.open(filepath)
            num_faces = min(int(request.form.get('num_faces', 10)), 50)
            fake_faces = generator.generate_fake_faces(original_image, num_faces)

            # Convert fake faces to base64
            fake_faces_data = []
            for i, face in enumerate(fake_faces):
                buffered = io.BytesIO()
                face.save(buffered, format="PNG")
                img_str = base64.b64encode(buffered.getvalue()).decode()
                fake_faces_data.append({
                    'id': i,
                    'image_data': f"data:image/png;base64,{img_str}"
                })

            result['generated_faces'] = fake_faces_data
            result['faces_generated'] = len(fake_faces_data)

        print(f"✅ Analysis complete: {result.get('final_prediction', 'Unknown')}")
        return jsonify(result)

    except Exception as e:
        print(f"❌ Analysis error: {e}")
        return jsonify({'success': False, 'error': f'Analysis failed: {str(e)}'})

    finally:
        # Clean up temporary file
        try:
            if os.path.exists(filepath):
                os.remove(filepath)
        except Exception as e:
            print(f"Warning: Could not remove temp file {filepath}: {e}")


@app.route('/test')
def test():
    return jsonify({
        'status': 'OK',
        'message': 'Deepfake Detection System is running!',
        'detector_ready': detector is not None,
        'model_type': 'TRAINED' if hasattr(detector, 'trained') else 'PRE-TRAINED'
    })


if __name__ == '__main__':
    print("🌐 Starting Flask server...")
    print("📱 Open http://localhost:5000 in your browser")
    app.run(debug=True, host='0.0.0.0', port=5000)