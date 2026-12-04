import pandas as pd

TARGET_WORD = "rahul"          # must match collect.py
INPUT_FILE = "keystroke_dataset.csv"
OUTPUT_FILE = "features.csv"


def extract_sample(sample_df):
    """Returns a feature dict (times in milliseconds) or None if the sample is invalid."""
    rows = sample_df.sort_values("timestamp", kind="stable")

    press_keys, press_times, release_times = [], [], {}
    open_presses = {}                                   # key -> queue of press indices

    for key, ev, t in zip(rows["key"], rows["event"], rows["timestamp"]):
        if ev == "press":
            press_keys.append(key)
            press_times.append(t)
            open_presses.setdefault(key, []).append(len(press_times) - 1)
        else:
            queue = open_presses.get(key)
            if queue:
                release_times[queue.pop(0)] = t

    n = len(TARGET_WORD)
    if "".join(press_keys) != TARGET_WORD or len(release_times) != n:
        return None

    press = press_times
    rel = [release_times[i] for i in range(n)]

    feats = {}
    for i in range(n):
        feats[f"hold_{i}_{TARGET_WORD[i]}"] = (rel[i] - press[i]) * 1000
    for i in range(n - 1):
        pair = f"{TARGET_WORD[i]}{TARGET_WORD[i + 1]}"
        feats[f"dd_{i}_{pair}"] = (press[i + 1] - press[i]) * 1000   # down-down
        feats[f"ud_{i}_{pair}"] = (press[i + 1] - rel[i]) * 1000    # flight (can be negative)
    feats["total_duration"] = (rel[-1] - press[0]) * 1000
    return feats


def main():
    try:
        df = pd.read_csv(INPUT_FILE, dtype={"key": str}, keep_default_na=False)
    except FileNotFoundError:
        print(f"{INPUT_FILE} not found. Run collect.py first.")
        return

    out, skipped = [], 0
    for sid, group in df.groupby("sample_id"):
        feats = extract_sample(group)
        if feats is None:
            skipped += 1
            continue
        feats["sample_id"] = sid
        out.append(feats)

    if not out:
        print("No valid samples extracted.")
        return

    features = pd.DataFrame(out)
    features.to_csv(OUTPUT_FILE, index=False)
    print(f"Extracted {len(features)} samples ({skipped} skipped) -> {OUTPUT_FILE}")
    print(f"{features.shape[1] - 1} features per sample")
    print(features.drop(columns="sample_id").describe().loc[["mean", "std"]].round(1).T)


if __name__ == "__main__":
    main()