"""Measure voice command accuracy: say each prompted command when asked."""
import speech_recognition as sr

COMMANDS = ["click", "double click", "right click", "enter", "delete",
            "scroll up", "scroll down", "stop listening", "type hello", "type good morning"]
ROUNDS = 3


def main():
    recognizer, correct, total = sr.Recognizer(), 0, 0
    with sr.Microphone() as source:
        recognizer.adjust_for_ambient_noise(source, duration=1)
        for command in COMMANDS * ROUNDS:
            print(f"Say: {command}")
            try:
                audio = recognizer.listen(source, timeout=5, phrase_time_limit=6)
                heard = recognizer.recognize_google(audio).lower().strip()
            except (sr.WaitTimeoutError, sr.UnknownValueError):
                heard = ""
            total += 1
            correct += heard == command
            print("  heard:", heard or "(nothing)")
    print(f"Command accuracy: {correct}/{total} = {correct / total:.1%}")


if __name__ == "__main__":
    main()
