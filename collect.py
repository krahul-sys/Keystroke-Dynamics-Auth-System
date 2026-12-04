import csv
import os
import sys
import threading
import time
from pynput import keyboard

TARGET_WORD = "rahul"          # keep lowercase for now (no Shift)
N_SAMPLES = 40                 # new samples to collect this run
DATA_FILE = "keystroke_dataset.csv"

done = threading.Event()
events = []        # (key, 'press'/'release', timestamp)
down = set()       # keys currently held (filters auto-repeat)
enter_down = False
dirty = False      # True if backspace was used
saved = 0
next_id = 0


def key_char(key):
    if isinstance(key, keyboard.KeyCode) and key.char is not None:
        return key.char
    return None


def prompt():
    print(f"[{saved + 1}/{N_SAMPLES}] Type '{TARGET_WORD}' then press Enter (Esc to quit)")


def finish_sample():
    global events, down, dirty, saved, next_id
    if not events:                      # stray Enter, ignore
        return

    presses = [k for k, e, _ in events if e == "press"]
    releases = [k for k, e, _ in events if e == "release"]
    ok = (not dirty) and presses == list(TARGET_WORD) and len(releases) == len(presses)

    batch = events
    events, down, dirty = [], set(), False

    if not ok:
        print("  x Typo / backspace / missing key -> discarded, try again")
        prompt()
        return

    with open(DATA_FILE, "a", newline="") as f:
        w = csv.writer(f)
        for key, ev, t in batch:
            w.writerow([next_id, key, ev, f"{t:.6f}"])
    next_id += 1
    saved += 1
    print(f"  ok sample saved ({saved}/{N_SAMPLES})")

    if saved >= N_SAMPLES:
        done.set()
    else:
        prompt()


def on_press(key):
    global enter_down, dirty
    if key == keyboard.Key.esc:
        done.set()
        return
    if key == keyboard.Key.enter:
        enter_down = True
        return
    if key == keyboard.Key.backspace:
        dirty = True
        return
    c = key_char(key)
    if c is None or c in down:          # ignore modifiers and auto-repeat
        return
    down.add(c)
    events.append((c, "press", time.perf_counter()))


def on_release(key):
    global enter_down
    if key == keyboard.Key.enter:
        if enter_down:                  # ignore the Enter used to launch the script
            enter_down = False
            finish_sample()
        return
    c = key_char(key)
    if c is None or c not in down:
        return
    down.discard(c)
    events.append((c, "release", time.perf_counter()))


def flush_stdin():
    """Remove leftover typed characters so they don't spill into your shell."""
    try:
        if os.name == "nt":
            import msvcrt
            while msvcrt.kbhit():
                msvcrt.getch()
        else:
            import termios
            termios.tcflush(sys.stdin, termios.TCIFLUSH)
    except Exception:
        pass


def main():
    global next_id
    if os.path.exists(DATA_FILE):
        with open(DATA_FILE, newline="") as f:
            ids = [int(r[0]) for r in csv.reader(f) if r and r[0].isdigit()]
        next_id = max(ids) + 1 if ids else 0
    else:
        with open(DATA_FILE, "w", newline="") as f:
            csv.writer(f).writerow(["sample_id", "key", "event", "timestamp"])

    print("=== KEYSTROKE COLLECTOR ===")
    print("Click on this terminal window and keep it focused.")
    prompt()

    listener = keyboard.Listener(on_press=on_press, on_release=on_release)
    listener.start()
    done.wait()
    listener.stop()
    flush_stdin()
    print(f"\nDone. {saved} new samples appended to {DATA_FILE}")


if __name__ == "__main__":
    main()