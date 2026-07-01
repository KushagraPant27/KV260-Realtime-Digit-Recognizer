import cv2
import numpy as np

import torch
from torchvision import transforms

from .model import MNISTCNN

class DigitRecognizer:

    def __init__(
            self,
            model_path,
            camera_index=0,
            width=640,
            height=480,
            min_area=500
    ):
        self.model_path=model_path
        self.camera_index=camera_index
        #configuration
        self.width=width
        self.height=height
        self.min_area=min_area

        self.device=torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        #runtime objects
        self.model=None
        self.cap=None

        self.transform=transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(
                (0.1307,),
                (0.3081,)
            )
        ])
        self._load_model()

    def _load_model(self):
        self.model=MNISTCNN().to(self.device)
        self.model.load_state_dict(
            torch.load(
                self.model_path,
                map_location=self.device
            )
        )

        self.model.eval()

    def _preprocess_frame(self, frame):
        gray=cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2GRAY
        )
        blur=cv2.GaussianBlur(
            gray,
            (5,5),
            0
        )

        _, thresh=cv2.threshold(
            blur,
            0,
            255,
            cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
        )
        return thresh
        
    def _find_digit(self, thresh):

        kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT,
            (3,3)
        )

        cleaned = cv2.morphologyEx(
            thresh,
            cv2.MORPH_OPEN,
            kernel
        )

        cleaned = cv2.morphologyEx(
            cleaned,
            cv2.MORPH_CLOSE,
            kernel
        )

        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
            cleaned,
            connectivity=8
        )

        if num_labels <= 1:
            return None

        largest_label = None
        largest_area = 0

        for label in range(1, num_labels):

            area = stats[label, cv2.CC_STAT_AREA]

            if area > largest_area and area > self.min_area:
                largest_area = area
                largest_label = label

        if largest_label is None:
            return None

        x = stats[largest_label, cv2.CC_STAT_LEFT]
        y = stats[largest_label, cv2.CC_STAT_TOP]
        w = stats[largest_label, cv2.CC_STAT_WIDTH]
        h = stats[largest_label, cv2.CC_STAT_HEIGHT]

        digit = cleaned[y:y+h, x:x+w]

        return digit, (x, y, w, h)
    
    def _preprocess_digit(self, digit):

        h,w=digit.shape
        if h>w:
            new_h=20
            new_w=max(1, int(w*20/h))
        else:
            new_w=20
            new_h=max(1, int(h*20/w))

        digit=cv2.resize(digit, (new_w, new_h))

        canvas=np.zeros((28,28), dtype=np.uint8)

        x_offset=(28-new_w)//2
        y_offset=(28-new_h)//2

        canvas[
            y_offset:y_offset+new_h,
            x_offset:x_offset+new_w
        ]=digit

        moments = cv2.moments(canvas)

        if moments["m00"] != 0:

            cx = int(moments["m10"] / moments["m00"])
            cy = int(moments["m01"] / moments["m00"])

            shift_x = 14 - cx
            shift_y = 14 - cy

            M = np.float32([
                [1, 0, shift_x],
                [0, 1, shift_y]
            ])

            canvas = cv2.warpAffine(
                canvas,
                M,
                (28, 28)
            )
        return canvas
    def _rotate_digit(self, digit, angle):
        """
        Rotate a digit around its center.
        """

        h, w = digit.shape

        center = (w // 2, h // 2)

        M = cv2.getRotationMatrix2D(
            center,
            angle,
            1.0
        )

        rotated = cv2.warpAffine(
            digit,
            M,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderValue=0
        )

        return rotated

    def _predict(self, digit):
    #Predict the digit and confidence score.
    # Convert image to tensor
        tensor = self.transform(digit)

        # Add batch dimension
        tensor = tensor.unsqueeze(0)

        # Move to CPU/GPU
        tensor = tensor.to(self.device)

        with torch.no_grad():

            output = self.model(tensor)

            probabilities = torch.softmax(output, dim=1)

            confidence, prediction = torch.max(
                probabilities,
                dim=1
            )

        return prediction.item(), confidence.item()
    def _predict_rotation_invariant(self, digit):
        best_prediction = None
        best_confidence = 0
        best_angle = 0

        for angle in range(0, 360, 45):

            rotated = self._rotate_digit(digit, angle)

            prediction, confidence = self._predict(rotated)

            if confidence > best_confidence:

                best_prediction = prediction
                best_confidence = confidence
        best_angle = angle

        for angle in range(best_angle-15,best_angle+16, 5):

            rotated = self._rotate_digit(digit, angle)

            prediction, confidence = self._predict(rotated)

            if confidence > best_confidence:

                best_prediction = prediction
                best_confidence = confidence
                best_angle = angle
        return (best_prediction, best_confidence, best_angle)

    def _draw(
        self,
        frame,
        bbox,
        prediction,
        confidence,
        angle
    ):
        """
        Draw bounding box and prediction information.
        """

        x, y, w, h = bbox

        # Bounding box
        cv2.rectangle(
            frame,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            2
        )

        # Prediction
        cv2.putText(
            frame,
            f"Prediction : {prediction}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        # Confidence
        cv2.putText(
            frame,
            f"Confidence : {confidence*100:.1f}%",
            (20, 75),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        return frame
    
    def _process_frame(self, frame):
        """
        Process one webcam frame.
        """

        display = frame.copy()

        thresh = self._preprocess_frame(frame)

        result = self._find_digit(thresh)

        if result is None:

            cv2.imshow("Threshold", thresh)

            return display

        digit, bbox = result

        digit = self._preprocess_digit(digit)

        prediction, confidence, angle = \
            self._predict_rotation_invariant(digit)

        display = self._draw(
            display,
            bbox,
            prediction,
            confidence,
            angle
        )

        cv2.imshow("Digit", digit)
        cv2.imshow("Threshold", thresh)

        return display
    
    def run(self):
        """
        Start webcam inference.
        """

        self.cap = cv2.VideoCapture(self.camera_index)

        self.cap.set(
            cv2.CAP_PROP_FRAME_WIDTH,
            self.width
        )

        self.cap.set(
            cv2.CAP_PROP_FRAME_HEIGHT,
            self.height
        )

        if not self.cap.isOpened():
            raise RuntimeError("Could not open webcam.")

        while True:

            ret, frame = self.cap.read()

            if not ret:
                break

            display = self._process_frame(frame)

            cv2.imshow(
                "Digit Recognizer",
                display
            )

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        self.stop()

        def stop(self):
            """
            Release resources.
            """

            if self.cap is not None:
                self.cap.release()

            cv2.destroyAllWindows()