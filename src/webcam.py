from recognizer import DigitRecognizer

recognizer = DigitRecognizer(
    model_path="../models/mnist_cnn.pth"
)

recognizer.run()