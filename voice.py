"""Background voice commands. Needs a microphone and an internet connection."""
import threading

import pyautogui
import speech_recognition as sr


def handle(text, stop):
    command = text.lower().strip()
    if command.startswith("type "):
        pyautogui.write(text.strip()[5:] + " ", interval=0.02)
    elif command == "click":
        pyautogui.click()
    elif command == "double click":
        pyautogui.doubleClick()
    elif command == "right click":
        pyautogui.rightClick()
    elif command == "enter":
        pyautogui.press("enter")
    elif command == "delete":
        pyautogui.press("backspace")
    elif command in ("scroll up", "scroll down"):
        pyautogui.scroll(500 if command.endswith("up") else -500)
    elif command == "stop listening":
        stop.set()


def listen(stop):
    recognizer = sr.Recognizer()
    try:
        with sr.Microphone() as source:
            recognizer.adjust_for_ambient_noise(source, duration=1)
            print("Voice ready.")
            while not stop.is_set():
                try:
                    audio = recognizer.listen(source, timeout=2, phrase_time_limit=6)
                    text = recognizer.recognize_google(audio)
                    print("Heard:", text)
                    handle(text, stop)
                except (sr.WaitTimeoutError, sr.UnknownValueError):
                    continue
                except sr.RequestError as error:
                    print("Speech service unavailable:", error)
                    stop.wait(5)
    except (OSError, AttributeError) as error:
        print("Microphone not available:", error)


def start():
    stop = threading.Event()
    threading.Thread(target=listen, args=(stop,), daemon=True).start()
    return stop
