import numpy as np
from PIL import Image, ImageDraw, ImageFilter
import random


class SimpleStyleGANGenerator:
    def __init__(self):
        print("🎨 StyleGAN Generator Initialized")

    def generate_fake_faces(self, original_image, num_faces=10):
        """Generate multiple fake faces based on original image"""
        try:
            # Analyze original image for color cues
            original_img = np.array(original_image)
            color_profile = self._analyze_color_profile(original_img)

            generated_faces = []
            for i in range(min(num_faces, 50)):  # Max 50 faces
                fake_face = self._generate_single_face(color_profile, i)
                generated_faces.append(fake_face)

            return generated_faces

        except Exception as e:
            print(f"Generation error: {e}")
            # Fallback to basic generation
            return [self._generate_basic_face() for _ in range(min(num_faces, 5))]

    def _analyze_color_profile(self, img_array):
        """Analyze color characteristics of original image"""
        if len(img_array.shape) == 3:
            avg_color = np.mean(img_array, axis=(0, 1))
            color_std = np.std(img_array, axis=(0, 1))
        else:
            avg_color = [np.mean(img_array)] * 3
            color_std = [np.std(img_array)] * 3

        return {
            'avg_color': avg_color,
            'color_std': color_std,
            'brightness': np.mean(avg_color)
        }

    def _generate_single_face(self, color_profile, seed):
        """Generate a single fake face with StyleGAN-like characteristics"""
        random.seed(seed)
        np.random.seed(seed)

        size = 256
        img = Image.new('RGB', (size, size), color='white')
        draw = ImageDraw.Draw(img)

        # Use color profile from original image with some variation
        base_color = tuple(np.clip(color_profile['avg_color'] +
                                   np.random.normal(0, 20, 3), 0, 255).astype(int))

        # Generate face shape
        face_points = self._generate_face_shape(size)

        # Draw smooth face
        self._draw_smooth_face(draw, face_points, base_color, size)

        # Add facial features
        self._add_facial_features(draw, size, seed)

        # Apply GAN-like post-processing
        img = self._apply_gan_artifacts(img, seed)

        return img

    def _generate_face_shape(self, size):
        """Generate realistic face shape"""
        center_x, center_y = size // 2, size // 2
        face_width = random.randint(80, 120)
        face_height = random.randint(100, 140)

        return {
            'center': (center_x, center_y),
            'width': face_width,
            'height': face_height
        }

    def _draw_smooth_face(self, draw, face_points, base_color, size):
        """Draw face with smooth gradients"""
        center_x, center_y = face_points['center']

        # Create multiple layers for smooth appearance
        for i in range(5):
            radius_x = face_points['width'] - i * 5
            radius_y = face_points['height'] - i * 5

            if radius_x <= 0 or radius_y <= 0:
                break

            # Adjust color for gradient effect
            color_factor = 1.0 - (i * 0.15)
            face_color = tuple(np.clip(np.array(base_color) * color_factor, 0, 255).astype(int))

            # Draw elliptical face shape
            bbox = [
                center_x - radius_x,
                center_y - radius_y,
                center_x + radius_x,
                center_y + radius_y
            ]

            draw.ellipse(bbox, fill=face_color, outline=None)

    def _add_facial_features(self, draw, size, seed):
        """Add eyes, nose, mouth with slight asymmetries"""
        random.seed(seed)

        # Eyes (slightly asymmetrical)
        eye_y = size // 3
        left_eye_x = size // 2 - 30 + random.randint(-5, 5)
        right_eye_x = size // 2 + 30 + random.randint(-5, 5)

        eye_size = random.randint(8, 15)

        # Eye whites
        draw.ellipse([left_eye_x - eye_size, eye_y - eye_size,
                      left_eye_x + eye_size, eye_y + eye_size], fill='white')
        draw.ellipse([right_eye_x - eye_size, eye_y - eye_size,
                      right_eye_x + eye_size, eye_y + eye_size], fill='white')

        # Pupils
        pupil_size = eye_size // 2
        draw.ellipse([left_eye_x - pupil_size, eye_y - pupil_size,
                      left_eye_x + pupil_size, eye_y + pupil_size], fill='blue')
        draw.ellipse([right_eye_x - pupil_size, eye_y - pupil_size,
                      right_eye_x + pupil_size, eye_y + pupil_size], fill='blue')

        # Mouth
        mouth_y = size * 2 // 3 + random.randint(-10, 10)
        mouth_width = random.randint(30, 50)
        draw.arc([size // 2 - mouth_width // 2, mouth_y,
                  size // 2 + mouth_width // 2, mouth_y + 20],
                 start=0, end=180, fill='red', width=3)

    def _apply_gan_artifacts(self, img, seed):
        """Apply GAN-like artifacts and smoothing"""
        random.seed(seed)

        # Random blur (GANs often have smooth textures)
        blur_radius = random.uniform(0.3, 1.2)
        img = img.filter(ImageFilter.GaussianBlur(blur_radius))

        # Add some noise (GAN artifacts)
        if random.random() > 0.7:
            img = self._add_gan_noise(img)

        return img

    def _add_gan_noise(self, img):
        """Add subtle GAN-like noise artifacts"""
        arr = np.array(img)
        noise = np.random.normal(0, 3, arr.shape).astype(np.uint8)
        noisy_arr = np.clip(arr.astype(int) + noise, 0, 255).astype(np.uint8)
        return Image.fromarray(noisy_arr)

    def _generate_basic_face(self):
        """Fallback face generation"""
        size = 256
        img = Image.new('RGB', (size, size), color='white')
        draw = ImageDraw.Draw(img)

        # Simple face
        draw.ellipse([50, 50, 206, 206], fill=(255, 220, 200))
        draw.ellipse([90, 100, 110, 120], fill='blue')  # Left eye
        draw.ellipse([146, 100, 166, 120], fill='blue')  # Right eye
        draw.arc([100, 140, 156, 170], start=0, end=180, fill='red', width=3)

        return img