import threading
import time

import joblib
import numpy as np
import pandas as pd

from extract_features import TARGET_WORD, extract_sample

MODEL_FILE = "model.joblib"
USER_NAME = "Rahul"


def score_attempt(events, model):
    """events: list of (key, 'press'/'release', timestamp). Returns (score, threshold) or None."""
    df = pd.DataFrame(events, columns=["key", "event", "timestamp"])
    feats = extract_sample(df)
    if feats is None:
        return None
    x = np.array([feats[c] for c in model["columns"]])
    score = (np.abs(x - model["mean"]) / model["mad"]).sum()
    
    # Increased leniency by multiplying the threshold by 1.3 (30% more forgiving)
    threshold = model["threshold"] * 1.3
    return score, threshold


def capture_attempt():
    """Listen for one typed attempt (ends when Enter is pressed and released)."""
    from pynput import keyboard

    events, down = [], set()
    state = {"enter_down": False, "dirty": False}
    done = threading.Event()

    def on_press(key):
        if key == keyboard.Key.enter:
            state["enter_down"] = True
            return
        if key == keyboard.Key.backspace:
            state["dirty"] = True
            return
        c = key.char if isinstance(key, keyboard.KeyCode) else None
        if c is None or c in down:
            return
        down.add(c)
        events.append((c, "press", time.perf_counter()))

    def on_release(key):
        if key == keyboard.Key.enter:
            if state["enter_down"]:
                state["enter_down"] = False
                if events:
                    done.set()
            return
        c = key.char if isinstance(key, keyboard.KeyCode) else None
        if c is None or c not in down:
            return
        down.discard(c)
        events.append((c, "release", time.perf_counter()))

    listener = keyboard.Listener(on_press=on_press, on_release=on_release)
    listener.start()
    done.wait()
    listener.stop()
    return None if state["dirty"] else events


def main():
    model = joblib.load(MODEL_FILE)
    print("=== KEYSTROKE LOGIN ===")
    print("Keep this terminal focused. Ctrl+C to quit.\n")

    while True:
        print("Type the password, then press Enter:")
        events = capture_attempt()
        result = score_attempt(events, model) if events else None

        if result is None:
            print("Invalid attempt (typo, backspace or wrong characters). Try again.\n")
            continue

        score, threshold = result
        print(f"  score = {score:.1f}  (limit = {threshold:.1f})")
        if score <= threshold:
            print(f"Access Granted: Welcome {USER_NAME}\n")
        else:
            print("Access Denied: Imposter Detected\n")


if __name__ == "__main__":
    main()