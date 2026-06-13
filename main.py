import cv2
import time
from inference_sdk import InferenceHTTPClient

# Initialize Roboflow Cloud Inference client
CLIENT = InferenceHTTPClient(
    api_url="https://detect.roboflow.com",
    api_key="GkSbfCcse678oXVRr3xS"
)

MODEL_ID = "my-first-project-gk3wv/2"  # example: "golf-ball-detector/2"

# Start webcam
cap = cv2.VideoCapture(0)

print("Starting webcam detection...")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Save frame temporarily to send
    cv2.imwrite("current_frame.jpg", frame)

    # Send frame to Roboflow cloud
    start = time.time()
    result = CLIENT.infer("current_frame.jpg", model_id=MODEL_ID)
    end = time.time()

    # Draw predictions
    for pred in result["predictions"]:
        x, y, w, h = int(pred["x"]), int(pred["y"]), int(pred["width"]), int(pred["height"])
        class_name = pred["class"]

        # Draw rectangle and label
        top_left = (x - w // 2, y - h // 2)
        bottom_right = (x + w // 2, y + h // 2)
        cv2.rectangle(frame, top_left, bottom_right, (0, 255, 0), 2)
        cv2.putText(frame, class_name, (x - w // 2, y - h // 2 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    # Show FPS and frame
    fps = 1 / (end - start)
    cv2.putText(frame, f"FPS: {fps:.2f}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    cv2.imshow("Roboflow Cloud Detection", frame)

    # Exit on 'q'
    if cv2.waitKey(1) == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()