from src.recognizer import DigitRecognizer


def main():

    recognizer = DigitRecognizer(
        model_path="models/mnist_cnn.pth"
    )

    recognizer.run()


if __name__ == "__main__":
    main()