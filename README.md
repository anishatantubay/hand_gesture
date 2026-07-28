
Play a one-octave piano (white + black keys) using only your webcam and your fingers.

## How it works

| Piece | Role |
|---|---|
| **OpenCV** | Captures webcam frames and draws the on-screen piano keys |
| **MediaPipe Hands** | Detects up to 2 hands per frame and tracks 21 landmarks per hand in real time |
| **NumPy** | Synthesizes piano-like tones on the fly (fundamental + decaying harmonics, no sample files needed) |
| **Pygame** | Low-latency mixer that plays the synthesized notes, with 32 channels so multiple notes can overlap |

### Touch detection
A single 2D webcam can't reliably measure how far your finger is from the "keyboard" in
3D space, so instead of trying to detect a physical downward press, this project treats
a fixed band at the bottom of the frame as the keyboard. A note plays the instant a
fingertip's (x, y) position enters that key's rectangle, using the **thumb, index, middle,
ring, and pinky tips** (MediaPipe landmark IDs 4, 8, 12, 16, 20) from each detected hand.

To stop a single lingering finger from re-triggering a note dozens of times a second,
each key has a short cooldown (0.35s) before it can fire again, and it briefly lights up
so you get visual feedback.

## Setup

```bash
pip install -r requirements.txt
python virtual_piano.py
```

You'll need a working webcam. First run may take a few extra seconds while MediaPipe
loads its hand-tracking model.

## Controls

| Key | Action |
|---|---|
| `q` | Quit |
| `+` | Shift the keyboard up one octave |
| `-` | Shift the keyboard down one octave |

## Customizing

- **More/fewer white keys**: change `num_white_keys` in `build_keyboard()`.
- **Different starting octave**: change `base_octave` in `PianoAudio(base_octave=4)` and
  the `base_octave = 4` line in `main()`.
- **Richer/different tone**: tweak the `harmonics` list inside `make_piano_tone()` —
  each tuple is `(frequency multiplier, relative volume, decay rate)`.
- **Bigger/smaller keyboard area**: adjust `keyboard_top = int(frame_h * 0.62)` in
  `build_keyboard()` to change how much of the frame the keys occupy.
- **Only one hand**: set `max_num_hands=1` in `main()` if you want tighter tracking
  performance instead of two-hand support.

## Troubleshooting

- **"Could not open webcam"** — make sure no other app (Zoom, Teams, etc.) is holding
  the camera, and that you granted camera permission to your terminal/IDE.
- **No sound** — confirm your system's default audio output device is working; pygame
  uses it via `pygame.mixer.init()`.
- **Laggy tracking** — lower the capture resolution (`cap.set(cv2.CAP_PROP_FRAME_WIDTH, ...)`)
  or set `max_num_hands=1`.
- **Keys mis-aligned with your fingers** — the video is mirrored (`cv2.flip`) to feel
  natural, like looking in a mirror; make sure you're moving toward the key that lights
  up rather than its mirror-opposite.
# hand_gesture
