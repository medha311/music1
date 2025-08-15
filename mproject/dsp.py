import numpy as np
import librosa

PITCH_CLASSES = ['C','C#','D','D#','E','F','F#','G','G#','A','A#','B']
MAJOR_PROFILE = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MINOR_PROFILE = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])

INTERVALS = {
    "unison": 0, "minor_3rd_up": 3, "major_3rd_up": 4,
    "perfect_5th_up": 7, "octave_up": 12,
    "minor_3rd_down": -3, "perfect_5th_down": -7, "octave_down": -12
}

def load_audio_mono(path, sr=44100):
    y, s = librosa.load(path, sr=sr, mono=True)
    return y.astype(np.float32), sr

def save_wav(path, y, sr):
    import soundfile as sf
    sf.write(path, y, sr)

def chroma_key_estimate(y, sr):
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr, bins_per_octave=12)
    ch_avg = chroma.mean(axis=1)
    ch_norm = ch_avg / (np.linalg.norm(ch_avg) + 1e-8)

    scores_major = [np.dot(np.roll(MAJOR_PROFILE, k) / np.linalg.norm(MAJOR_PROFILE), ch_norm) for k in range(12)]
    scores_minor = [np.dot(np.roll(MINOR_PROFILE, k) / np.linalg.norm(MINOR_PROFILE), ch_norm) for k in range(12)]

    if max(scores_major) >= max(scores_minor):
        return PITCH_CLASSES[int(np.argmax(scores_major))], "major"
    else:
        return PITCH_CLASSES[int(np.argmax(scores_minor))], "minor"

def quality_pitch_shift(y, sr, semitones):
    try:
        import pyrubberband as prb
        return prb.pitch_shift(y, sr, n_semitones=semitones).astype(np.float32)
    except:
        return librosa.effects.pitch_shift(y, sr=sr, n_steps=semitones).astype(np.float32)

def mix_signals(signals):
    L = max(len(s) for s in signals)
    mix = np.zeros(L, dtype=np.float32)
    for s in signals:
        if len(s) < L:
            s = np.pad(s, (0, L-len(s)))
        mix += s
    mix = mix / (np.max(np.abs(mix)) + 1e-8)
    return mix

def apply_effects(y_mono, sr):
    from pedalboard import Pedalboard, Reverb, Compressor
    stereo = np.stack([y_mono, y_mono])
    board = Pedalboard([Compressor(), Reverb()])
    return board(stereo, sr)
