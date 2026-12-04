# WORKSHOP 5 :License Plate Detection Using OpenCV and Haar Cascade Classifier
# NAME : UDHAYA S
# REG NO : 212225230287

## Aim

To detect license plates in a car image using OpenCV and the Haar Cascade Classifier.

## Requirements

- Anaconda
- Jupyter Notebook
- Python
- OpenCV
- NumPy
- Matplotlib
- Car image (`car.png`)
- Haar Cascade Classifier

## Description

License Plate Detection is a computer vision technique used to identify the license plate region in a vehicle image.

In this experiment, OpenCV and the Haar Cascade Classifier are used to detect the license plate. The input image is converted into grayscale, and the classifier identifies the possible license plate region.

## Steps

1. Open Jupyter Notebook using Anaconda.
2. Import the required Python libraries.
3. Load the Haar Cascade Classifier.
4. Read the car image (`car.png`).
5. Display the original car image.
6. Convert the image into grayscale.
7. Apply histogram equalization to improve image contrast.
8. Detect the license plate using the Haar Cascade Classifier.
9. Draw a bounding box around the detected license plate.
10. Crop and save the detected license plate region.
11. Display the final detection output.

## Algorithm

Car Image (`car.png`)
↓
Read Input Image
↓
Display Original Image
↓
Convert to Grayscale
↓
Apply Histogram Equalization
↓
Haar Cascade Classifier
↓
License Plate Detection
↓
Draw Bounding Box
↓
Crop and Save License Plate
↓
Display Final Output
### PROGRAM:
~~~
import cv2
import matplotlib.pyplot as plt

# Name: Udhaya S
# License Plate Detection using Haar Cascade

# Step 1: Load the Haar Cascade file from OpenCV
cascade_path = cv2.data.haarcascades + "haarcascade_russian_plate_number.xml"

plate_cascade = cv2.CascadeClassifier(cascade_path)

# Step 2: Read the car image
image = cv2.imread("car.png")

if image is None:
    raise FileNotFoundError("car.png not found. Check the image location.")

# Step 3: Display the original image
plt.figure(figsize=(8, 6))
plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
plt.title("Original Car Image")
plt.axis("off")
plt.show()

# Step 4: Convert image to grayscale
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# Step 5: Apply histogram equalization
gray = cv2.equalizeHist(gray)

# Step 6: Detect license plates
plates = plate_cascade.detectMultiScale(
    gray,
    scaleFactor=1.1,
    minNeighbors=3,
    minSize=(20, 20)
)

# Step 7: Draw bounding boxes and crop plates
output_image = image.copy()

if len(plates) == 0:
    print("No license plate detected. Try a clearer car image.")
else:
    print("License plate detected:", len(plates))

    for i, (x, y, w, h) in enumerate(plates, start=1):

        # Draw rectangle around the plate
        cv2.rectangle(
            output_image,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            3
        )

        # Crop the detected plate
        plate_crop = image[y:y+h, x:x+w]

        # Save cropped plate
        cv2.imwrite(f"detected_plate_{i}.png", plate_crop)

        # Display cropped plate
        plt.figure(figsize=(6, 3))
        plt.imshow(cv2.cvtColor(plate_crop, cv2.COLOR_BGR2RGB))
        plt.title("Cropped License Plate")
        plt.axis("off")
        plt.show()

    # Step 8: Save the final output
    cv2.imwrite("license_plate_output.png", output_image)
    
    # Step 9: Display the detected image
    plt.figure(figsize=(8, 6))
    plt.imshow(cv2.cvtColor(output_image, cv2.COLOR_BGR2RGB))
    plt.title("License Plate Detection Output")
    plt.axis("off")
    plt.show()
~~~
### output :
<img width="560" height="801" alt="image" src="https://github.com/user-attachments/assets/6f7f341c-cd2d-45a5-869c-5421a51e7425" /><br>



    

## Result

The license plate detection experiment was performed using OpenCV and the Haar Cascade Classifier. The detected license plate region was highlighted using a bounding box and saved as an output image.


Haar Cascade Classifier: https://github.com/opencv/opencv/tree/master/data/haarcascades

**Platform:** Anaconda + Jupyter Notebook
