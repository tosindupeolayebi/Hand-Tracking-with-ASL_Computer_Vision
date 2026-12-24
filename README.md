# Real-Time ASL Fingerspelling Recogniser

Recognises 24 static letters of the American Sign Language alphabet from a laptop webcam and speaks them aloud. Letters can also be collected into words. J and Z are not included because they involve movement.

## How it works

1. **Hand tracking:** a pre-trained MediaPipe model finds 21 landmarks (x, y, z) on the hand in each frame.
2. **Data collection:** I recorded my own labelled dataset of about 6,800 samples over several sessions, using my right hand.
3. **Preprocessing:** landmarks are centred on the wrist and scaled, so position and distance from the camera matter less.
4. **Model:** a random forest classifier (100 trees, scikit-learn).
5. **Live app:** a letter is accepted only after 20 frames in a row agree with at least 40% confidence, then spoken with pyttsx3.

## Results

A **session** is one run of the recording script, from opening it to closing it. I recorded five:

| Session | Letters recorded | Samples | Accuracy when held out |
|---|---|---|---|
| 1 | all 24 | 2,400 | 85.7% |
| 2 | 23 (no X) | 2,400 | 85.1% |
| 3 | 11 | 1,200 | 90.3% |
| 4 | H, R, U, V, X | 500 | 99.6% |
| 5 | R, U, V | 300 | 72.0% |

For each test, the model trains on four sessions and is tested on the fifth. This avoids testing on frames almost identical to the training ones. The headline figure of about 85% comes from sessions 1 and 2, which cover nearly the whole alphabet. The others cover only some letters, so their scores are not comparable.

## Challenges

### Similar handshapes

The percentages below combine all five held-out session tests. Sessions covered different letters, so read them as a guide to which letters are hard.

| Letter | Correct | Most often mistaken for |
|---|---|---|
| T | 59% | S (29%) |
| S | 70% | T (25%) |
| R | 82% | U (16%) |
| U | 84% | V (10%) |
| V | 93% | U (6%) |
| A | 98% | rarely confused |

**A, S and T** are all closed fists that differ mainly in where the thumb sits: beside the fist (A), across the front (S) or between the index and middle fingers (T). The likely problem is that the thumb is small and partly hidden, so its landmarks are harder to estimate. In the combined results S and T were the main pair, although in one earlier test T was read as A almost every time.

**R, U and V** all raise the index and middle fingers. They differ only in whether those fingers are crossed (R), touching (U) or apart (V). These are small differences in position, and crossing depends on depth, which a single webcam can only estimate.

Other difficult letters were O (often read as C), and D and X (often read as each other).

### Hand angle

An early five-letter model often failed on Y when my hand was tilted differently from the training recordings. Recording more sessions at varied angles helped.

### Recording mistakes

In one round I recorded P twice and missed X. Checking the sample count for each letter and session revealed it.

## Why J and Z are not included

J and Z are defined by movement: J traces a curve with the little finger, and Z traces the letter's shape with the index finger. This model classifies one frame at a time, so it sees the handshape but not the path. Supporting them needs recorded movement sequences and a model that uses them.

## Limitations

- Trained and tested on **one signer**, so accuracy for other people is unknown.
- Recognises fingerspelling only, not full sign language.

## Running it

```
pip install mediapipe opencv-python numpy pandas scikit-learn joblib pyttsx3
```

Download [hand_landmarker.task](https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task) into the project folder.

| Script | Purpose |
|---|---|
| `hand_landmarker.py` | check that hand tracking works (q quits) |
| `signed_letters_collection.py` | record samples (press a letter; Esc quits) |
| `model_training.py` | train and evaluate the model |
| `live_trial.py` | speak each letter (q quits) |
| `spelling.py` | spell words (Space speaks, Backspace deletes, Esc quits) |

## Next steps

- Test with other signers and add their data.
- Add fingertip distances as features to separate similar letters.
- Add J and Z using movement over time.
