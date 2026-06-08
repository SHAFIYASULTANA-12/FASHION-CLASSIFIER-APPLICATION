# ===============================================
# IMPORT REQUIRED LIBRARIES
# ===============================================

# OpenCV library for video processing, frame extraction,
# drawing rectangles, and image manipulation
import cv2

# PyTorch library used for deep learning model loading
import torch

# NumPy used for numerical operations and vector handling
import numpy as np

# PIL (Python Imaging Library) used for image loading and conversions
from PIL import Image

# torchvision provides pretrained models and image transformations
from torchvision import models, transforms

# Ultralytics YOLO for object detection (detecting people in video)
from ultralytics import YOLO

# Used to measure similarity between two feature vectors
from sklearn.metrics.pairwise import cosine_similarity

# Function used in Google Colab to display images
from google.colab.patches import cv2_imshow

# Used to upload files in Google Colab
from google.colab import files

# Library for displaying images using matplotlib
import matplotlib.pyplot as plt


# =====================================================
# CLOTHING FEATURE ENCODER
# =====================================================

# This class is responsible for converting a clothing image
# into a numerical feature vector using a pretrained CNN

class ClothingEncoder:

    def __init__(self):

        # Load pretrained MobileNetV2 model
        # MobileNetV2 is a lightweight CNN trained on ImageNet dataset
        # It can extract high-level visual features from images
        self.model = models.mobilenet_v2(pretrained=True)

        # Remove the classifier layer
        # Normally MobileNet predicts classes like dog, cat, car
        # But we don't need classification — we need feature vectors
        # So we replace the classifier with Identity
        self.model.classifier = torch.nn.Identity()

        # Set the model to evaluation mode
        # This disables training behaviors like dropout
        self.model.eval()

        # Define image preprocessing pipeline
        # Every image must be converted to the same format
        self.transform = transforms.Compose([

            # Resize image to 224x224
            # MobileNet expects this size
            transforms.Resize((224,224)),

            # Convert image to PyTorch tensor
            transforms.ToTensor(),

            # Normalize image pixels
            # Values become centered around 0
            transforms.Normalize([0.5]*3,[0.5]*3)
        ])


    # --------------------------------------------------
    # Function to convert image → feature vector
    # --------------------------------------------------
    def encode(self,img):

        # Apply preprocessing transformations
        img = self.transform(img)

        # Add batch dimension
        # Shape becomes: (1,3,224,224)
        img = img.unsqueeze(0)

        # Disable gradient calculation (faster inference)
        with torch.no_grad():

            # Pass image through CNN
            vec = self.model(img)

        # Convert tensor to numpy vector
        return vec.numpy().flatten()



# =====================================================
# SIMILARITY FUNCTION
# =====================================================

# This function calculates similarity between two vectors
# using cosine similarity

def similarity_score(v1,v2):

    # Cosine similarity measures angle between two vectors
    # Value range:
    # 1  → identical
    # 0  → unrelated
    # -1 → opposite

    return cosine_similarity([v1],[v2])[0][0]



# =====================================================
# MAIN AI SYSTEM
# =====================================================

# This class combines object detection + feature matching

class FashionVideoAnalyzer:

    def __init__(self,threshold=0.75):

        # Inform user that models are loading
        print("🚀 Loading AI models...")

        # Load YOLOv8 detection model
        # yolov8n is the lightweight version
        self.detector = YOLO("yolov8n.pt")

        # Initialize clothing feature encoder
        self.encoder = ClothingEncoder()

        # Similarity threshold
        # If similarity >= threshold → clothing match
        self.threshold = threshold

        print("✅ System Ready!")


    # --------------------------------------------------
    # LOAD REFERENCE IMAGE
    # --------------------------------------------------
    def load_reference(self,path):

        # Open reference image
        img = Image.open(path).convert("RGB")

        # Convert reference image into feature vector
        self.reference_vec = self.encoder.encode(img)

        # Display reference image
        plt.imshow(img)
        plt.title("Reference Clothing")
        plt.axis("off")
        plt.show()



    # --------------------------------------------------
    # VIDEO ANALYSIS FUNCTION
    # --------------------------------------------------
    def analyze(self,video_path):

        # Open video file
        cap = cv2.VideoCapture(video_path)

        # Get total number of frames in video
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        # Analyze only 7 frames to speed up processing
        step = max(total_frames//7,1)

        # Frame counter
        frame_id = 0

        # Number of frames displayed
        shown_frames = 0

        # Flag to check if match found
        match_found = False


        # Read video frame by frame
        while cap.isOpened():

            ret,frame = cap.read()

            # If frame not read correctly → break loop
            if not ret:
                break


            # Skip frames except selected ones
            if frame_id % step != 0:
                frame_id += 1
                continue


            # Run YOLO detection
            results = self.detector(frame,verbose=False)[0]


            # Loop through detected objects
            for box in results.boxes:

                # Class 0 in COCO dataset = PERSON
                if int(box.cls) != 0:
                    continue


                # Extract bounding box coordinates
                x1,y1,x2,y2 = map(int,box.xyxy[0])

                # Crop detected person
                person = frame[y1:y2,x1:x2]


                try:

                    # Convert OpenCV image → PIL image
                    pil_img = Image.fromarray(
                        cv2.cvtColor(person,cv2.COLOR_BGR2RGB)
                    )

                    # Extract clothing features
                    vec = self.encoder.encode(pil_img)

                    # Compare with reference clothing
                    score = similarity_score(self.reference_vec,vec)

                    # Determine match
                    match = score >= self.threshold


                    if match:
                        match_found = True


                    # Bounding box color
                    color = (0,255,0) if match else (0,0,255)

                    # Label text
                    label = f"{'MATCH' if match else 'NOT MATCH'} ({score:.2f})"


                    # Draw rectangle
                    cv2.rectangle(frame,(x1,y1),(x2,y2),color,3)

                    # Write label above box
                    cv2.putText(frame,label,(x1,y1-10),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.7,color,2)

                except:
                    pass


            # Display frame
            cv2_imshow(frame)

            shown_frames += 1
            frame_id += 1


            # Stop after showing 7 frames
            if shown_frames >= 7:
                break


        # Release video capture
        cap.release()


        # Final result
        print("\n=========================")
        if match_found:
            print("✅ FINAL RESULT: MATCH FOUND")
        else:
            print("❌ FINAL RESULT: NO MATCH FOUND")
        print("=========================")



# =====================================================
# INTERACTIVE SYSTEM
# =====================================================

def run_system():

    print("\n👕 AI CLOTHING FILTER SYSTEM\n")

    # Ask user to upload reference image
    print("📤 Upload REFERENCE IMAGE")
    uploaded_img = files.upload()

    # Get uploaded image name
    ref_img = list(uploaded_img.keys())[0]

    # Ask user to upload video
    print("📤 Upload VIDEO")
    uploaded_vid = files.upload()

    # Get uploaded video name
    video = list(uploaded_vid.keys())[0]

    # Initialize AI system
    ai = FashionVideoAnalyzer()

    # Load reference clothing
    ai.load_reference(ref_img)

    # Analyze video
    ai.analyze(video)


# =====================================================
# RUN PROGRAM
# =====================================================

run_system()