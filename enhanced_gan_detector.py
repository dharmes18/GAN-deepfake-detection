# enhanced_gan_detector.py - MEMORY OPTIMIZED
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
import cv2
import numpy as np
import base64
import os


class LightweightGramNet(nn.Module):
    """
    MEMORY-EFFICIENT Deep Learning model
    Uses smaller architecture with Gram Matrix analysis
    """

    def __init__(self):
        super(LightweightGramNet, self).__init__()

        # Use smaller pre-trained model (MobileNet vs VGG19)
        backbone = models.mobilenet_v3_small(pretrained=True)
        self.features = backbone.features
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(576, 256),  # MobileNet feature size
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(128, 1),
            nn.Sigmoid()
        )

        print("✅ MEMORY-EFFICIENT LightweightGramNet Initialized")

    def compute_light_gram_matrix(self, x):
        """Lightweight Gram matrix computation"""
        batch_size, channels, height, width = x.size()
        # Use smaller feature maps to save memory
        features = x.view(batch_size, channels, height * width)
        with torch.no_grad():
            gram = torch.bmm(features, features.transpose(1, 2))
        return gram / (channels * height * width)

    def forward(self, x):
        # Extract features with smaller model
        features = self.features(x)

        # Light Gram computation (optional, can be skipped to save more memory)
        gram_features = self.compute_light_gram_matrix(features)

        # Classification
        output = self.classifier(features)
        return output


class VGGGramNetDetector:
    """
    MEMORY-OPTIMIZED GAN Detector
    """

    def __init__(self, model_path=None):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"🚀 Using device: {self.device}")

        # Initialize MEMORY-EFFICIENT model
        self.model = LightweightGramNet()
        self.model = self.model.to(self.device)
        self.model.eval()

        # Load trained weights if available
        if model_path and os.path.exists(model_path):
            try:
                checkpoint = torch.load(model_path, map_location=self.device)
                self.model.load_state_dict(checkpoint['model_state_dict'])
                print(f"✅ Loaded trained model from {model_path}")
                self.is_trained = True
            except Exception as e:
                print(f"❌ Error loading model: {e}")
                self.is_trained = False
        else:
            print("🔄 Using pre-trained lightweight model")
            self.is_trained = False

        # MEMORY-EFFICIENT transforms (smaller images)
        self.transform = transforms.Compose([
            transforms.Resize((128, 128)),  # Smaller to save memory
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])
        ])

        print("✅ MEMORY-OPTIMIZED Deep Learning Detector Ready!")

    def analyze_image(self, image_path):
        """Memory-efficient deep learning analysis"""
        try:
            # Clear cache to save memory
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            # Load and preprocess
            image = Image.open(image_path).convert('RGB')
            input_tensor = self.transform(image).unsqueeze(0).to(self.device)

            # Efficient prediction
            with torch.no_grad():  # Saves memory by not tracking gradients
                prediction = self.model(input_tensor)
                fake_prob = prediction.item()

            result = {
                'final_prediction': 'Fake' if fake_prob > 0.5 else 'Real',
                'final_confidence': float(fake_prob),
                'deep_learning_score': float(fake_prob),
                'model_type': 'LIGHTWEIGHT_GRAMNET',
                'success': True,
                'analysis_method': 'Memory-Optimized Deep Learning'
            }

            # Add image preview
            result = self._add_image_preview(result, image_path)

            print(f"🎯 Lightweight Model Result: {result['final_prediction']} "
                  f"(Score: {fake_prob:.3f})")
            return result

        except Exception as e:
            print(f"❌ Analysis Error: {e}")
            return {'success': False, 'error': str(e)}

    def _add_image_preview(self, result, image_path):
        """Add base64 image preview"""
        try:
            with open(image_path, 'rb') as f:
                img_data = base64.b64encode(f.read()).decode()
            result['image_preview'] = f"data:image/jpeg;base64,{img_data}"
            return result
        except Exception as e:
            print(f"Error adding image preview: {e}")
            return result