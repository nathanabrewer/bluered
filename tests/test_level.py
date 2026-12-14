"""Level matching (prepare.match_level) and the rest guard's grammar, on
synthetic spectrograms; no model or data needed.

    python3 -I -B tests/test_level.py
"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "runtime"))
import generate as G  # noqa: E402
import prepare as P  # noqa: E402
import tokens as T  # noqa: E402

SILENT = float(np.log(1e-6))


def song(gain, bands=96, frames=3000, seed=0):
    """A log-mel 'song': noise bursts on a beat in the lowest `bands` bands,
    silence above them, the power scaled by `gain` (natural-log units)."""
    rng = np.random.default_rng(seed)
    power = np.zeros((frames, 96))
    beat = (np.arange(frames) % 50) < 10
    power[:, :bands] = rng.uniform(0.2, 1.0, (frames, bands)) * np.where(beat, 1.0, 0.05)[:, None] * np.exp(gain)
    return np.log(power + 1e-6).astype(np.float32)


def check(name, ok):
    print(("ok   " if ok else "FAIL ") + name)
    return ok


def main():
    good = True
    loud = song(4.5)
    level = P.loud_level(loud)
    out, g = P.match_level(loud, below=level - 1)
    good &= check("a song in the range comes back unchanged", g == 0.0 and np.array_equal(out, loud))

    quiet = song(-1.0)
    out, g = P.match_level(quiet)
    good &= check(f"a quiet song is raised to the target ({P.loud_level(out):.2f} vs {P.LEVEL_TARGET})",
                  abs(P.loud_level(out) - P.LEVEL_TARGET) < 0.02 and g > 0)

    dark = song(-1.0, bands=40)
    out, _ = P.match_level(dark)
    good &= check("silent bands stay silent after a gain", np.allclose(out[:, 40:], SILENT, atol=1e-4))

    full, half = P.loud_level(song(2.0)), P.loud_level(song(2.0, bands=48))
    good &= check(f"a band-limited mix is not taken for a much quieter one ({full:.2f} vs {half:.2f})", full - half < 0.8)

    out, g = P.match_level(song(6.0), below=float("inf"))
    good &= check("'all' brings a loud song down to the target", g < 0 and abs(P.loud_level(out) - P.LEVEL_TARGET) < 0.02)

    # The live writer gains and measures the frames it has, a slice at a time;
    # its whole-file map equals generate.py's only if slices give the same values.
    m = song(-0.5, frames=7001, seed=3)
    whole_gain, whole_power = P.apply_gain(m, 3.3), P.frame_power(P.apply_gain(m, 3.3))
    same = all(np.array_equal(whole_gain[a:b], P.apply_gain(m[a:b], 3.3)) and
               np.array_equal(whole_power[a:b], P.frame_power(P.apply_gain(m[a:b], 3.3)))
               for a, b in ((0, 1), (5, 805), (6200, 7001), (3333, 3334)))
    good &= check("a slice's gain and power equal the whole song's, value for value", same)

    # The rest guard: right after SEP the grammar allows EOS; with must_note it
    # does not until a note is written.
    C = G.classes(torch.device("cpu"))
    prefix = T.header(3, "Standard", 16) + [T.SEP]
    free = G.make_allow(C, len(prefix), 0, {}, True, 3, {})(prefix)
    held = G.make_allow(C, len(prefix), 0, {}, True, 3, {}, must_note=True)(prefix)
    good &= check("without the guard a window may end at once", bool(free[T.ID["EOS"]]))
    good &= check("with the guard it may not, and may still go on", not bool(held[T.ID["EOS"]]) and bool(held.any()))
    note = next(i for i, n in enumerate(T.NAMES) if n.startswith("NOTE_"))
    d = next(i for i, n in enumerate(T.NAMES) if n.startswith("DIR_"))
    after = G.make_allow(C, len(prefix), 0, {}, True, 3, {}, must_note=True)(prefix + [T.TIME0 + 300, note, d])
    good &= check("once a note is written the window may end", bool(after[T.ID["EOS"]]))
    print("all passed" if good else "FAILED")
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main())
