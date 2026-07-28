import time
import numpy as np
import cv2
import mediapipe as mp
import pygame

SAMPLE_RATE = 44100

def note_frequency(semitones_from_a4: int) -> float:
    """Equal-tempered frequency, A4 = 440 Hz reference."""
    return 440.0 * (2.0 ** (semitones_from_a4 / 12.0))


def make_piano_tone(freq: float, duration: float = 1.0, volume: float = 0.5) -> np.ndarray:
    """
    Build a stereo int16 waveform that sounds more like a piano than a
    plain sine wave, by summing a fundamental + a few decaying harmonics
    and applying an exponential (percussive) amplitude envelope.
    """
    t = np.linspace(0, duration, int(SAMPLE_RATE * duration), endpoint=False)

    # Fundamental + harmonics (each quieter and decaying a bit faster)
    harmonics = [
        (1.0, 1.0, 6.0),   # (relative freq multiplier, relative amp, decay rate)
        (2.0, 0.5, 7.0),
        (3.0, 0.25, 8.0),
        (4.0, 0.12, 9.0),
    ]

    wave = np.zeros_like(t)
    for mult, amp, decay in harmonics:
        wave += amp * np.sin(2 * np.pi * freq * mult * t) * np.exp(-decay * t)

    # Normalize, apply a tiny attack fade-in to avoid clicks, then scale to int16
    wave = wave / np.max(np.abs(wave) + 1e-9)
    attack_samples = int(0.005 * SAMPLE_RATE)
    if attack_samples > 0:
        wave[:attack_samples] *= np.linspace(0, 1, attack_samples)

    wave = (wave * volume * 32767).astype(np.int16)
    stereo = np.column_stack((wave, wave))  # duplicate to stereo
    return np.ascontiguousarray(stereo)


class PianoAudio:
    """Owns the pygame mixer and a cache of pre-rendered Sound objects."""

    # White keys of one octave, in order, as semitone offsets from C
    WHITE_KEY_OFFSETS = {
        "C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11,
    }
    # Black keys (sharps) - which white key they sit after
    BLACK_KEY_OFFSETS = {
        "C#": 1, "D#": 3, "F#": 6, "G#": 8, "A#": 10,
    }

    def __init__(self, base_octave: int = 4):
        pygame.mixer.pre_init(frequency=SAMPLE_RATE, size=-16, channels=2, buffer=256)
        pygame.mixer.init()
        pygame.mixer.set_num_channels(32)  # allow lots of simultaneous notes
        self.base_octave = base_octave
        self._cache = {}

    def _semitone_offset(self, note_name: str, octave: int) -> int:
        offsets = {**self.WHITE_KEY_OFFSETS, **self.BLACK_KEY_OFFSETS}
        # semitones from A4 (A4 = octave 4, offset 9)
        return (offsets[note_name] - 9) + (octave - 4) * 12

    def get_sound(self, note_name: str, octave: int) -> pygame.mixer.Sound:
        key = (note_name, octave)
        if key not in self._cache:
            freq = note_frequency(self._semitone_offset(note_name, octave))
            wave = make_piano_tone(freq, duration=1.2, volume=0.6)
            self._cache[key] = pygame.sndarray.make_sound(wave)
        return self._cache[key]

    def play(self, note_name: str, octave: int):
        self.get_sound(note_name, octave).play()


# --------------------------------------------------------------------------
# 2. ON-SCREEN KEYBOARD LAYOUT
# --------------------------------------------------------------------------

class Key:
    def __init__(self, note, octave, x, y, w, h, is_black=False):
        self.note = note
        self.octave = octave
        self.x, self.y, self.w, self.h = x, y, w, h
        self.is_black = is_black
        self.last_played = 0.0
        self.active_until = 0.0  # for the little "lit up" flash

    def contains(self, px, py):
        return self.x <= px <= self.x + self.w and self.y <= py <= self.y + self.h

    def rect(self):
        return (self.x, self.y, self.w, self.h)


def build_keyboard(frame_w, frame_h, base_octave, num_white_keys=8):
    """
    Lay out `num_white_keys` white keys spanning most of the frame width,
    positioned in a band at the bottom of the frame, plus their black keys.
    8 white keys = one full octave, C to C.
    """
    white_names = ["C", "D", "E", "F", "G", "A", "B", "C"]
    black_after = {"C": "C#", "D": "D#", "F": "F#", "G": "G#", "A": "A#"}

    keyboard_top = int(frame_h * 0.62)
    keyboard_h = frame_h - keyboard_top - 10
    margin = 20
    usable_w = frame_w - 2 * margin
    white_w = usable_w // num_white_keys

    keys = []
    octave = base_octave
    for i, name in enumerate(white_names):
        x = margin + i * white_w
        oct_for_key = octave + (1 if (name == "C" and i > 0) else 0)
        keys.append(Key(name, oct_for_key, x, keyboard_top, white_w - 2, keyboard_h))

    # Black keys, centered on the boundary between adjacent white keys
    black_w = int(white_w * 0.55)
    black_h = int(keyboard_h * 0.6)
    for i, name in enumerate(white_names[:-1]):
        if name in black_after:
            x_center = margin + (i + 1) * white_w
            x = x_center - black_w // 2
            oct_for_key = octave + (1 if name in ("A",) and False else 0)
            oct_for_key = octave  # black keys share the octave of the white key before them
            keys.append(Key(black_after[name], oct_for_key, x, keyboard_top,
                             black_w, black_h, is_black=True))

    return keys


def draw_keyboard(frame, keys, flash_color=(80, 200, 255)):
    now = time.time()
    # Draw white keys first, then black keys on top
    for k in sorted(keys, key=lambda k: k.is_black):
        if k.is_black:
            color = (30, 30, 30)
        else:
            color = (255, 255, 255)

        if now < k.active_until:
            color = flash_color

        cv2.rectangle(frame, (k.x, k.y), (k.x + k.w, k.y + k.h), color, -1)
        border_color = (0, 0, 0)
        cv2.rectangle(frame, (k.x, k.y), (k.x + k.w, k.y + k.h), border_color, 2)

        if not k.is_black:
            label = f"{k.note}{k.octave}"
            text_color = (0, 0, 0)
            cv2.putText(frame, label, (k.x + 8, k.y + k.h - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, text_color, 1, cv2.LINE_AA)


# --------------------------------------------------------------------------
# 3. HAND TRACKING + MAIN LOOP
# --------------------------------------------------------------------------

FINGERTIP_IDS = [4, 8, 12, 16, 20]  # thumb, index, middle, ring, pinky (MediaPipe indices)
KEY_COOLDOWN = 0.35   # seconds before the same key can retrigger
FLASH_DURATION = 0.25  # how long a pressed key stays highlighted


def main():
    mp_hands = mp.solutions.hands
    mp_draw = mp.solutions.drawing_utils
    mp_styles = mp.solutions.drawing_styles

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    if not cap.isOpened():
        print("ERROR: Could not open webcam. Check that a camera is connected "
              "and not in use by another application.")
        return

    audio = PianoAudio(base_octave=4)

    hands = mp_hands.Hands(
        max_num_hands=2,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.6,
    )

    keys = None
    base_octave = 4

    print("Virtual Piano running. Press 'q' to quit, '+' / '-' to change octave.")

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Failed to read frame from webcam.")
            break

        frame = cv2.flip(frame, 1)  # mirror for a natural "in front of a mirror" feel
        h, w, _ = frame.shape

        if keys is None:
            keys = build_keyboard(w, h, base_octave)

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)

        # Draw the keyboard first so hand landmarks render on top of it
        draw_keyboard(frame, keys)

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                mp_draw.draw_landmarks(
                    frame, hand_landmarks, mp_hands.HAND_CONNECTIONS,
                    mp_styles.get_default_hand_landmarks_style(),
                    mp_styles.get_default_hand_connections_style(),
                )

                for tip_id in FINGERTIP_IDS:
                    lm = hand_landmarks.landmark[tip_id]
                    px, py = int(lm.x * w), int(lm.y * h)

                    cv2.circle(frame, (px, py), 8, (0, 255, 0), cv2.FILLED)

                    # Check black keys first (they sit "on top of" white keys)
                    hit = None
                    for k in keys:
                        if k.is_black and k.contains(px, py):
                            hit = k
                            break
                    if hit is None:
                        for k in keys:
                            if not k.is_black and k.contains(px, py):
                                hit = k
                                break

                    if hit is not None:
                        now = time.time()
                        if now - hit.last_played > KEY_COOLDOWN:
                            audio.play(hit.note, hit.octave)
                            hit.last_played = now
                            hit.active_until = now + FLASH_DURATION

        cv2.putText(frame, "q: quit   +/-: change octave", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)

        cv2.imshow("Hand Gesture Virtual Piano", frame)

        key_pressed = cv2.waitKey(1) & 0xFF
        if key_pressed == ord('q'):
            break
        elif key_pressed in (ord('+'), ord('=')):
            base_octave = min(base_octave + 1, 7)
            keys = build_keyboard(w, h, base_octave)
        elif key_pressed == ord('-'):
            base_octave = max(base_octave - 1, 1)
            keys = build_keyboard(w, h, base_octave)

    cap.release()
    cv2.destroyAllWindows()
    hands.close()


if __name__ == "__main__":
    main()