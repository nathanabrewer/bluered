"""Write a map while the song arrives: the trained map maker in hops, for a
live stream or a whole file, behind a small HTTP service for web pages on
this computer.

    python3 -I runtime/live.py serve [--port 8830] [--model-dir FOLDER | --models FILE.json]

How it writes. The offline generator (generate.py) reads 8-second windows:
the first 2 seconds hold notes it already placed, and it writes the other 6.
Live, the audio after "now" doesn't exist yet, so each step writes a shorter
stretch, a hop, once the audio has reached the end of the hop plus a
lookahead. Past the audio that has arrived, the window is silence, which the
model reads as the song ending, so a longer lookahead writes better maps and
a shorter one answers sooner. A whole file is the same writer with 6-second
hops and the full song in hand, which gives generate.py's map exactly.

One session can write several difficulties (ranks) of the same song: the
audio and spectrogram are kept once, each hop's window is encoded once, and
every rank's decoder writes from that encoding in turn, each with the random
stream a session of that rank alone would use, so each rank's map is the one
it would be alone. Audio a client sends is queued and answered at once; the
writer takes it into the spectrogram before its next step.

The service (127.0.0.1 only; answers pages served from this computer):

    GET    /health               models, sample rate, defaults, multiRank
    POST   /sessions             {model, rank 0-4 or ranks [r, ...], char,
                                  mode "live"|"file", hop, lookahead (seconds),
                                  temperature, seed, level "raise"|"all"|"none",
                                  restGuard true|false} (level and the rest
                                  guard as generate.py; while a song streams,
                                  its level is measured from what has arrived)
    POST   /sessions/ID/audio    mono float32 samples at the sample rate
                                  (little-endian); ?final=1 with the last part
    POST   /sessions/ID/file     (file mode) the song file itself, as bytes;
                                  ?name=song.mp3 tells its type. Decoded and
                                  analysed exactly as training read songs, so
                                  the map doesn't depend on the client's
                                  decoder; it writes generate.py's map
    GET    /sessions/ID?since=N  heard, written (seconds), note speed, tempo,
                                  the objects from index N on, done (all of
                                  the first rank); levels: each rank's
                                  written, objects (from ?since_<rank>=N, or
                                  since=N1,N2,... one per rank), next, njs.
                                  &wait=S: first wait up to S seconds (10 at
                                  most) until all the audio sent before the
                                  read is written as far as it allows
    DELETE /sessions/ID

Models come from one of:
- `--model-dir DIR`: a folder of downloaded release files. Its models.json
  (the release manifest) names each file with its sha256, licence and what
  it was trained on; a file whose sha256 differs is refused, and so is one
  the manifest doesn't list.
- `--models FILE.json`: a list of {"id", "label", "ckpt", "private"?,
  "licence"?, "trained_on"?, "release"?}.
- By default the `models` folder beside `runtime/`, as with --model-dir.
/health lists each model with its sha256, release, licence and what it was
trained on.
"""
import argparse
import json
import math
import os
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import generate as G  # noqa: E402
import prepare as P  # noqa: E402
import tokens as T  # noqa: E402

SR, HOP, N_FFT = P.SAMPLE_RATE, P.HOP, P.N_FFT
SILENCE = float(np.log(1e-6))
CTX = int(T.CONTEXT * T.TICKS)
WINDOW = T.N_TIME
# While a song streams, its level is measured from what has arrived; before
# this many seconds the estimate is too unsteady to act on.
LIVE_LEVEL_AFTER = 10
MAX_SECONDS = 20 * 60          # a session holds at most this much audio
MAX_WAIT = 10.0                # the longest a read may wait for the writer (?wait=)
MAX_FILE_BYTES = 128 * 1024 * 1024   # the headsets' song size limit
AUDIO_TYPES = {".mp3", ".ogg", ".egg", ".wav", ".flac", ".m4a", ".aac", ".opus"}
IDLE_SECONDS = 15 * 60         # sessions nobody reads for this long are dropped


_BLAS = []


def one_blas_thread():
    """A context in which numpy's BLAS uses one thread. Each piece of audio
    needs one small matrix product (its new frames onto the mel bands); a
    BLAS that wakes all its threads for it took 130 ms instead of 0.14 ms on
    a busy machine (load 150 on 10 cores), and that per piece, whatever its
    size. threadpoolctl comes with librosa (through scikit-learn)."""
    if not _BLAS:
        from threadpoolctl import ThreadpoolController
        _BLAS.append(ThreadpoolController())
    return _BLAS[0].limit(limits=1, user_api="blas")


def grown(buf, used, need):
    """`buf` with room for `need` rows: itself if it has it, else a copy of its
    first `used` rows in a buffer at least twice as long. Doubling keeps the
    copying to about one pass over everything ever added, however small the
    pieces."""
    if need <= len(buf):
        return buf
    out = np.empty((max(need, 2 * len(buf)),) + buf.shape[1:], buf.dtype)
    out[:used] = buf[:used]
    return out


class Mel:
    """Log-mel frames of audio that arrives in pieces, equal to prepare.mel()
    on the whole file: frame k is centred on sample k * HOP (librosa's
    center=True with zero padding), and a frame is computed once the samples
    its window needs have arrived (or the audio has ended).

    Samples and frames live in buffers that double when full, so adding a
    piece costs about its own length, not the length of everything heard
    before it. `samples` and `frames` are views of what has been filled."""

    def __init__(self):
        import librosa
        self.fb = librosa.filters.mel(sr=SR, n_fft=N_FFT, n_mels=P.N_MELS, fmin=P.FMIN, fmax=P.FMAX).astype(np.float32)
        self.win = np.hanning(N_FFT + 1)[:-1].astype(np.float32)   # periodic Hann, as librosa's "hann"
        self._samples, self._ns = np.zeros(SR * 16, np.float32), 0
        self._frames, self._nf = np.zeros((1600, P.N_MELS), np.float32), 0
        self.final = False
        # The song's level (prepare.match_level): "raise" (songs quieter than
        # the training's range brought to its usual level), "all", or None.
        self.level, self.gain = "raise", 0.0
        self._power, self._np = np.zeros(1600), 0      # each raw frame's power, as frames arrive
        self._level_at, self._exact = None, None      # (frames, final) last measured; the whole song's (gained, power, loud)

    @property
    def samples(self):
        return self._samples[:self._ns]

    @samples.setter
    def samples(self, y):
        self._samples = np.asarray(y, np.float32)
        self._ns = len(self._samples)

    @property
    def frames(self):
        return self._frames[:self._nf]

    @frames.setter
    def frames(self, f):
        self._frames = np.asarray(f, np.float32)
        self._nf = len(self._frames)
        self._np, self._level_at, self._exact = 0, None, None

    @property
    def seconds(self):
        return self._ns / SR

    def add(self, x, final=False):
        x = np.asarray(x, np.float32)
        if len(x):
            self._samples = grown(self._samples, self._ns, self._ns + len(x))
            self._samples[self._ns:self._ns + len(x)] = x
            self._ns += len(x)
        self.final = self.final or final
        self._compute()

    def _compute(self):
        half, n = N_FFT // 2, self._ns
        end = 1 + n // HOP if self.final else (max(0, (n - half) // HOP + 1) if n >= half else 0)
        k0 = self._nf
        if end <= k0:
            return
        s0, s1 = k0 * HOP - half, (end - 1) * HOP + half
        seg = np.zeros(s1 - s0, np.float32)
        a, b = max(s0, 0), min(s1, n)
        seg[a - s0:b - s0] = self._samples[a:b]
        idx = np.arange(N_FFT)[None, :] + HOP * np.arange(end - k0)[:, None]
        spec = np.abs(np.fft.rfft(seg[idx] * self.win, axis=1)) ** 2
        with one_blas_thread():
            power = spec @ self.fb.T
        logmel = np.log(power + 1e-6).astype(np.float16).astype(np.float32)
        self._frames = grown(self._frames, self._nf, end)
        self._frames[k0:end] = logmel
        self._nf = end

    def set_whole(self, y, frames=None):
        """A whole song at once: the training's own analysis (prepare.mel_of),
        or `frames` already made with it."""
        self.samples = np.asarray(y, np.float32)
        self.frames = P.mel_of(self.samples)[0].astype(np.float32) if frames is None else frames
        self.final = True

    def update_level(self):
        """The gain for the frames so far. With the whole song in hand (final),
        exactly generate.py's (prepare.match_level on all of it). While it
        streams, from the loud level heard so far, once LIVE_LEVEL_AFTER
        seconds have arrived: the first step of match_level, without its
        settling near the floor."""
        at = (self._nf, self.final)
        if at == self._level_at:
            return
        self._level_at, self._exact = at, None
        if not self.level or not self._nf:
            self.gain = 0.0
            return
        below = float("inf") if self.level == "all" else P.LEVEL_FLOOR
        if self.final:
            gained, self.gain = P.match_level(self.frames, below=below)
            power = P.frame_power(gained)
            self._exact = (gained, power, float(np.percentile(power, 90)))
            return
        if self._nf < LIVE_LEVEL_AFTER * T.TICKS:
            self.gain = 0.0
            return
        level = float(np.percentile(self._heard_power(), 90))
        self.gain = P.LEVEL_TARGET - level if level < below and abs(level - P.LEVEL_TARGET) >= 0.01 else 0.0

    def gained(self, a, b):
        """Frames [a, b) at the song's level."""
        self.update_level()
        if self._exact is not None:
            return self._exact[0][a:b]
        f = self._frames[a:b]
        return P.apply_gain(f, self.gain) if self.gain else f

    def window(self, start):
        """The model's window at `start`, at the song's level; frames not heard
        yet (or outside the song) read as silence."""
        a, b = max(start, 0), min(start + T.N_TIME, self._nf)
        x = np.full((T.N_TIME, P.N_MELS), float(np.log(1e-6)), dtype=np.float32)
        if b > a:
            x[a - start:b - start] = self.gained(a, b)
        return x

    def power(self, a, b):
        """Each frame's power in [a, b), at the song's level (for the rest guard)."""
        self.update_level()
        return self._exact[1][a:b] if self._exact is not None else P.frame_power(self.gained(a, b))

    def loud(self):
        """The song's loud level at its level (the rest guard's reference)."""
        self.update_level()
        if self._exact is not None:
            return self._exact[2]
        heard = self._heard_power()
        return float(np.percentile(heard, 90)) + self.gain if len(heard) else 0.0

    def _heard_power(self):
        """Each raw frame's power so far, computed once per frame as frames arrive."""
        if self._np < self._nf:
            self._power = grown(self._power, self._np, self._nf)
            self._power[self._np:self._nf] = P.frame_power(self._frames[self._np:self._nf])
            self._np = self._nf
        return self._power[:self._np]


def sniff(data):
    """A file extension from a song file's first bytes, for the decoder."""
    if data[:3] == b"ID3" or data[:2] in (b"\xff\xfb", b"\xff\xf3", b"\xff\xf2"):
        return ".mp3"
    if data[:4] == b"OggS":
        return ".ogg"
    if data[:4] == b"RIFF" and data[8:12] == b"WAVE":
        return ".wav"
    if data[:4] == b"fLaC":
        return ".flac"
    if data[4:8] == b"ftyp":
        return ".m4a"
    return ""


def decode_file(data, name=""):
    """Mono samples at the models' rate from a song file's bytes, through the
    training's own loading (prepare.load_audio)."""
    import tempfile
    ext = os.path.splitext(name)[1].lower()
    ext = ext if ext in AUDIO_TYPES else sniff(data)
    if ext == ".egg":
        ext = ".ogg"
    if not ext:
        raise ValueError("not a song file this service reads (MP3, Ogg Vorbis, WAV, FLAC or M4A)")
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "song" + ext)
        with open(path, "wb") as f:
            f.write(data)
        try:
            return P.load_audio(path)
        except Exception as e:  # noqa: BLE001 - reported to the client
            raise ValueError(f"the song didn't decode: {type(e).__name__}: {e}") from None


class Writer:
    """One difficulty, written window by window as the audio allows."""

    def __init__(self, model, dev, rank=4, char="Standard", temperature=0.9, seed=1, rules=True, rest_guard=True):
        import torch
        self.model, self.dev, self.rank, self.char = model, dev, rank, char
        self.temperature, self.rules, self.rest_guard = temperature, rules, rest_guard
        self.C = G.classes(torch.device("cpu"))
        self.gen = torch.Generator().manual_seed(seed + rank)
        self.njs, self.objects, self.hands, self.lasts, self.rot = None, [], {}, {}, 0.0
        self.written = 0                  # ticks: everything before this is final
        self.cells = {}                   # (colour, lane, row) -> last tick, for the repeat filter
        self.seen = set()

    def step(self, mel, keep_end, heard=None):
        """Write [written, keep_end) from `mel` (frames that exist so far;
        later ones read as silence). Returns the new objects. `heard`: the
        window's model.hear() made already, when several ranks of one
        session share it (the window starts CTX before `written`)."""
        import torch
        if self.njs is None:
            self.njs = G.predict_njs(self.model, mel.window(0), self.rank, self.char, self.dev, self.C)
        start = self.written - CTX
        keep_end = min(keep_end, start + WINDOW)
        context = [o for o in self.objects if start <= o["tick"] < start + CTX]
        if context:
            prefix, _ = T.encode_window([(o["tick"], o["order"], o["toks"], o["rot"]) for o in context], start, self.rank, self.char, self.njs)
            prefix = prefix[:-1]
        else:
            prefix = T.header(self.rank, self.char, self.njs, self.rot) + [T.SEP]
        # The rest guard, as generate.py: after REST_GUARD ticks with no note,
        # over audible music, the window has to write a note.
        must = False
        if self.rules and self.rest_guard:
            a, b = max(start + CTX, 0), min(start + WINDOW, len(mel.frames))
            last_note = max((self.lasts[c] for c in (0, 1) if c in self.lasts), default=0)
            must = b > a and start + CTX - last_note >= G.REST_GUARD and float(np.median(mel.power(a, b))) >= mel.loud() - G.AUDIBLE
        rules = G.make_allow(self.C, len(prefix), start, self.hands, self.rules, self.rank, self.lasts, must)
        stop_at = keep_end - start

        def allow(toks):
            # Stop once the window has moved past the stretch being kept.
            for t in reversed(toks[len(prefix):]):
                if T.is_time(t):
                    if t - T.TIME0 >= stop_at:
                        only = torch.zeros_like(self.C["eos"])
                        only[T.EOS] = True
                        return only
                    break
            return rules(toks)

        state = torch.random.get_rng_state()
        torch.random.set_rng_state(self.gen.get_state())
        try:
            window = None if heard is not None else torch.tensor(mel.window(start), device=self.dev)
            out = self.model.generate(window, prefix, temperature=self.temperature, allow=allow, heard=heard)
        finally:
            self.gen.set_state(torch.random.get_rng_state())
            torch.random.set_rng_state(state)
        written, rot = G.read_body(out[len(prefix):], start, self.rot)
        kept = [o for o in written if self.written <= o["tick"] < keep_end]
        # The guard rails follow every object in the kept stretch, in the
        # order written, as generate.py does; repeats are filtered after.
        for o in kept:
            G.remember(o, self.hands, self.lasts)
        self.rot = rot if len(kept) == len(written) else (kept[-1]["rot"] if kept else self.rot)
        new = []
        for o in sorted(kept, key=lambda o: (o["tick"], o["order"])):
            key = (o["tick"], o["kind"], o.get("c"), o.get("x"), o.get("y"))
            if key in self.seen:
                continue
            if o["kind"] == "note":
                cell = (o["c"], o["x"], o["y"])
                if cell in self.cells and o["tick"] - self.cells[cell] < 15:
                    continue
                self.cells[cell] = o["tick"]
            self.seen.add(key)
            new.append(o)
        self.objects.extend(new)
        self.written = keep_end
        return new


def public(o):
    """An object as the page reads it (times in seconds)."""
    out = {"t": round(o["tick"] / T.TICKS, 3), "kind": o["kind"], "x": o["x"], "y": o["y"]}
    if o["kind"] == "note":
        out.update(c=o["c"], d=o["d"])
    elif o["kind"] == "wall":
        out.update(w=o["w"], h=o["h"], dur=o["dur"])
    return out


class Level:
    """One difficulty of a session: its writer and what has been published of
    it (the objects, as the page reads them, and how far they reach)."""

    def __init__(self, writer):
        self.writer, self.rank = writer, writer.rank
        self.objects, self.written, self.njs, self.step_seconds = [], 0, None, 0.0


def sync(dev):
    """Wait for the device's queued work, so a step's parts are timed apart."""
    import torch
    if dev.type == "mps":
        torch.mps.synchronize()
    elif dev.type == "cuda":
        torch.cuda.synchronize()


class Session:
    """One song, written at one or more difficulties (ranks) that share its
    audio, its spectrogram and each window's encoding; each rank's decoder
    writes from that encoding in turn.

    Two locks: `lock` is the writer's, held while the spectrogram grows and a
    step writes; `state` is small and never held while writing. Audio from a
    client goes on a queue under `state` and the client is answered at once;
    the writer takes the queue into the spectrogram before each step. Reads
    see the published levels under `state`; a read may wait (wait_settled)
    until the writer has written all that the audio received before it
    allows."""

    def __init__(self, sid, model_id, writers, mode, hop, lookahead):
        self.id, self.model_id, self.mode = sid, model_id, mode
        self.levels = [Level(w) for w in writers]
        self.writer = writers[0]          # the first rank: the session's own fields describe it
        self.hop = int(round(hop * T.TICKS))
        self.lookahead = int(round(lookahead * T.TICKS))
        self.mel, self.lock, self.state = Mel(), threading.Lock(), threading.Lock()
        self.changed = threading.Condition(self.state)
        self.pending, self.pending_final, self.received = [], False, 0
        # Audio requests counted in, taken into the spectrogram, and taken
        # when the writer last found nothing more to write.
        self.arrivals, self.taken, self.settled = 0, 0, 0
        self.error, self.bpm, self.touched = None, None, time.time()
        self.step_seconds, self.finished = 0.0, False
        self.tempo_asked = False

    @property
    def objects(self):
        return self.levels[0].objects

    def receive(self, x, final=False):
        """(any thread) Queue samples for the writer; returns the seconds
        received in all, or None if they would pass MAX_SECONDS."""
        with self.state:
            if (self.received + len(x)) / SR > MAX_SECONDS:
                return None
            if len(x):
                self.pending.append(x)
            self.received += len(x)
            self.arrivals += 1
            self.pending_final = self.pending_final or final
            return self.received / SR

    def wait_settled(self, seconds):
        """(a reader, holding `state`) Wait up to `seconds` until the writer has
        taken in every audio request that arrived before this call and
        written all that it allows (or the song is done, or failed)."""
        target, end = self.arrivals, time.time() + seconds
        while self.settled < target and not self.finished and not self.error:
            left = end - time.time()
            if left <= 0:
                return
            self.changed.wait(left)

    def fail(self, why):
        """(the writer) Stop the session with `why` for the page."""
        with self.state:
            self.error = why
            self.changed.notify_all()

    def take_audio(self):
        """(the writer, under `lock`) The queued samples into the spectrogram."""
        with self.state:
            pieces, final = self.pending, self.pending_final
            self.pending, self.taken = [], self.arrivals
        if pieces or (final and not self.mel.final):
            x = pieces[0] if len(pieces) == 1 else np.concatenate(pieces) if pieces else np.zeros(0, np.float32)
            self.mel.add(x, final)

    def ready(self):
        """The next stretch to write, or None while the audio hasn't reached it."""
        w = self.writer
        frames = len(self.mel.frames)
        if self.mel.final and w.written >= frames:
            return None
        keep_end = w.written + self.hop
        if self.mel.final:
            return min(keep_end, max(frames, w.written + 1))
        return keep_end if frames >= keep_end + self.lookahead else None

    @property
    def done(self):
        return self.mel.final and self.writer.written >= len(self.mel.frames)

    def settle(self):
        """(the writer, under `lock`, with nothing ready to write) Publish that
        the audio taken so far is all written, and whether the song is."""
        with self.state:
            self.finished, self.settled = self.done, self.taken
            self.changed.notify_all()

    def step(self, keep_end):
        """(the writer, under `lock`) Write [written, keep_end) at every rank:
        the window is encoded once and each rank's decoder writes from it, in
        turn, each with its own random stream (as a session of that rank
        alone would), so every rank's map is the one it would be alone."""
        import torch
        t0 = time.time()
        w, mel = self.writer, self.mel
        if w.njs is None:
            # Every rank's note speed from one encoding of the first window.
            with torch.no_grad():
                first = w.model.encode(torch.tensor(mel.window(0), device=w.dev).unsqueeze(0))
            for lv in self.levels:
                lv.writer.njs = G.predict_njs(w.model, None, lv.rank, lv.writer.char, w.dev, lv.writer.C, memory=first)
        heard = w.model.hear(torch.tensor(mel.window(w.written - CTX), device=w.dev))
        sync(w.dev)
        written = []
        for lv in self.levels:
            t = time.time()
            new = lv.writer.step(mel, keep_end, heard=heard)
            written.append((lv, [public(o) for o in new], time.time() - t))
        with self.state:
            for lv, new, seconds in written:
                lv.objects.extend(new)
                lv.written, lv.njs, lv.step_seconds = lv.writer.written, lv.writer.njs, seconds
            self.step_seconds = time.time() - t0
            self.finished = self.done
            self.changed.notify_all()


def tempo(samples):
    try:
        import librosa
        bpm, _ = librosa.beat.beat_track(y=samples, sr=SR)
        bpm = float(np.atleast_1d(bpm)[0])
        return round(bpm, 2) if 40 <= bpm <= 260 else None
    except Exception:  # noqa: BLE001 - the tempo only drives the stage's pulse
        return None


class Service:
    def __init__(self, models):
        import torch
        self.models = models
        self.loaded = {}
        self.sessions = {}
        self.lock = threading.Lock()
        self.dev = G.device() if hasattr(G, "device") else torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        self.wake = threading.Event()
        threading.Thread(target=self.run, daemon=True).start()

    def model(self, mid):
        import release
        if mid not in self.loaded:
            spec = next(m for m in self.models if m["id"] == mid)
            # A release file (.safetensors) or a training checkpoint.
            self.loaded[mid] = release.load(spec["ckpt"], self.dev)
        return self.loaded[mid]

    def create(self, req):
        mid = req.get("model") or self.models[0]["id"]
        if not any(m["id"] == mid for m in self.models):
            raise ValueError(f"no model {mid!r}")
        mode = req.get("mode", "live")
        if mode == "file":
            # generate.py's windows; the first waits for 8 s of audio, which
            # the note speed is predicted from.
            hop, lookahead = 6.0, 2.0
        else:
            hop, lookahead = float(req.get("hop", 1.0)), float(req.get("lookahead", 2.0))
            if not (0.25 <= hop <= 6.0 and 0.0 <= lookahead <= 6.0 - hop + 1e-9):
                raise ValueError("hop must be 0.25-6 s and hop + lookahead at most 6 s")
        if "ranks" in req:
            ranks = req["ranks"]
            if not isinstance(ranks, list) or not ranks:
                raise ValueError("ranks is a list of difficulties, each 0 (Easy) to 4 (Expert+)")
            ranks = [int(r) for r in ranks]
            if "rank" in req and int(req["rank"]) != ranks[0]:
                raise ValueError("rank, given with ranks, has to be the first of them (the one the session's own fields describe)")
        else:
            ranks = [int(req.get("rank", 4))]
        if not all(0 <= r <= 4 for r in ranks):
            raise ValueError("rank is 0 (Easy) to 4 (Expert+)")
        level = req.get("level", "raise")
        if level not in ("raise", "all", "none"):
            raise ValueError('level is "raise" (the default), "all" or "none"')
        if len(set(ranks)) != len(ranks):
            raise ValueError("each rank at most once in ranks")
        with self.lock:
            model = self.model(mid)
            writers = [Writer(model, self.dev, r, req.get("char", "Standard"),
                              float(req.get("temperature", 0.9)), int(req.get("seed", 1)),
                              rest_guard=bool(req.get("restGuard", True))) for r in ranks]
            s = Session(uuid.uuid4().hex[:12], mid, writers, mode, hop, lookahead)
            s.mel.level = None if level == "none" else level
            self.sessions[s.id] = s
        return s

    def run(self):
        while True:
            busy = False
            with self.lock:
                for sid, s in list(self.sessions.items()):
                    if time.time() - s.touched > IDLE_SECONDS:
                        del self.sessions[sid]
            for s in list(self.sessions.values()):
                with s.lock:
                    if s.error:
                        continue
                    try:
                        s.take_audio()
                        keep_end = s.ready()
                        if keep_end is None:
                            s.settle()
                            continue
                        s.step(keep_end)
                        if not s.tempo_asked and (s.mel.final or s.mel.seconds >= 20):
                            # The tempo only drives the stage's pulse; it is worked out
                            # beside the writing, never in its way.
                            s.tempo_asked = True
                            clip = s.mel.samples[-SR * 60:].copy()
                            threading.Thread(target=lambda s=s, clip=clip: setattr(s, "bpm", tempo(clip)), daemon=True).start()
                    except Exception as e:  # noqa: BLE001 - reported to the page
                        s.fail(f"{type(e).__name__}: {e}")
                    busy = True
            if not busy:
                self.wake.wait(0.05)
                self.wake.clear()

    @staticmethod
    def sinces(s, query):
        """Where each rank's objects are read from: `since` (one number, or one
        per rank in the session's order) and `since_<rank>`, which wins."""
        listed = [max(0, int(v or 0)) for v in query.get("since", ["0"])[0].split(",")]
        out = {}
        for i, lv in enumerate(s.levels):
            own = query.get(f"since_{lv.rank}")
            out[lv.rank] = max(0, int(own[0] or 0)) if own else listed[i] if i < len(listed) else 0
        return listed[0], out

    def status(self, s, since=0, sinces=None):
        """A session as the page reads it; the caller holds s.state. The
        session's own fields are its first rank's; `levels` has every rank."""
        sinces = sinces or {}
        first = s.levels[0]
        return {"id": s.id, "model": s.model_id, "mode": s.mode, "ranks": [lv.rank for lv in s.levels],
                "heard": round(s.received / SR, 3), "written": round(first.written / T.TICKS, 3), "njs": first.njs,
                "bpm": s.bpm, "stepSeconds": round(s.step_seconds, 3),
                "stepSecondsPerRank": {str(lv.rank): round(lv.step_seconds, 3) for lv in s.levels},
                "objects": first.objects[since:], "next": len(first.objects),
                "levels": {str(lv.rank): {"written": round(lv.written / T.TICKS, 3), "objects": lv.objects[sinces.get(lv.rank, 0):],
                                          "next": len(lv.objects), "njs": lv.njs} for lv in s.levels},
                "done": s.finished, "error": s.error}


def loopback_origin(origin):
    try:
        u = urlparse(origin)
        return u.scheme == "http" and u.hostname in ("127.0.0.1", "localhost")
    except ValueError:
        return False


def handler(service):
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def cors(self):
            origin = self.headers.get("Origin", "")
            if origin and loopback_origin(origin):
                self.send_header("Access-Control-Allow-Origin", origin)
                self.send_header("Vary", "Origin")
                self.send_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS")
                self.send_header("Access-Control-Allow-Headers", "Content-Type")
                self.send_header("Access-Control-Allow-Private-Network", "true")

        def reply(self, code, body):
            data = json.dumps(body).encode()
            self.send_response(code)
            self.cors()
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def body(self):
            n = int(self.headers.get("Content-Length", "0") or 0)
            return self.rfile.read(n) if n else b""

        def session(self, parts):
            s = service.sessions.get(parts[1]) if len(parts) > 1 else None
            if s:
                s.touched = time.time()
            return s

        def do_OPTIONS(self):
            self.send_response(204)
            self.cors()
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self):
            u = urlparse(self.path)
            parts = [p for p in u.path.split("/") if p]
            if parts == ["health"]:
                return self.reply(200, {"ok": True, "sampleRate": SR, "models": [
                    {"id": m["id"], "label": m["label"], "private": bool(m.get("private")), "sha256": m.get("sha256"),
                     "release": m.get("release"), "licence": m.get("licence"), "trained_on": m.get("trained_on")}
                    for m in service.models], "default": service.models[0]["id"], "ranks": G.NAMES, "multiRank": True})
            if parts[:1] == ["sessions"]:
                s = self.session(parts)
                if not s:
                    return self.reply(404, {"error": "no such session"})
                query = parse_qs(u.query)
                try:
                    since, sinces = service.sinces(s, query)
                    wait = min(max(float(query.get("wait", ["0"])[0] or 0), 0.0), MAX_WAIT)
                except ValueError:
                    return self.reply(400, {"error": "since is a number (or one per rank, comma-separated), since_<rank> "
                                                     "a number, wait seconds"})
                with s.state:
                    if wait > 0:
                        # Everything the audio sent before this read allows,
                        # as soon as it is written.
                        s.wait_settled(wait)
                    body = service.status(s, since, sinces)
                return self.reply(200, body)
            self.reply(404, {"error": "not found"})

        def do_POST(self):
            u = urlparse(self.path)
            parts = [p for p in u.path.split("/") if p]
            try:
                if parts == ["sessions"]:
                    s = service.create(json.loads(self.body() or b"{}"))
                    with s.state:
                        body = service.status(s)
                    return self.reply(200, body)
                if len(parts) == 3 and parts[0] == "sessions" and parts[2] == "file":
                    s = self.session(parts)
                    if not s:
                        return self.reply(404, {"error": "no such session"})
                    if s.mode != "file":
                        return self.reply(400, {"error": "send a file only to a file-mode session; live sessions take samples"})
                    n = int(self.headers.get("Content-Length", "0") or 0)
                    if n <= 0 or n > MAX_FILE_BYTES:
                        return self.reply(413, {"error": f"song files can be up to {MAX_FILE_BYTES // 1048576} MiB"})
                    if s.received > 0:
                        return self.reply(409, {"error": "this session has its audio already"})
                    import librosa
                    y = decode_file(self.rfile.read(n), parse_qs(u.query).get("name", [""])[0])
                    if len(y) / SR > MAX_SECONDS:
                        return self.reply(413, {"error": f"a session holds at most {MAX_SECONDS // 60} minutes"})
                    # The analysis runs before the writer's lock is taken, so
                    # other sessions keep writing meanwhile.
                    frames = P.mel_of(np.asarray(y, np.float32))[0].astype(np.float32)
                    with s.lock:
                        with s.state:
                            had = s.received > 0
                            if not had:
                                s.received, s.arrivals = len(y), s.arrivals + 1
                                s.taken = s.arrivals
                        if not had:
                            s.mel.set_whole(y, frames)
                    if had:
                        return self.reply(409, {"error": "this session has its audio already"})
                    service.wake.set()
                    return self.reply(200, {"heard": round(s.mel.seconds, 3), "sampleRate": SR,
                                            "decoder": f"librosa {librosa.__version__}"})
                if len(parts) == 3 and parts[0] == "sessions" and parts[2] == "audio":
                    s = self.session(parts)
                    if not s:
                        return self.reply(404, {"error": "no such session"})
                    raw = self.body()
                    x = np.frombuffer(raw[: len(raw) // 4 * 4], dtype="<f4")
                    final = parse_qs(u.query).get("final", ["0"])[0] == "1"
                    # Queued for the writer, which takes it before its next
                    # step: the answer never waits for a step to finish.
                    heard = s.receive(np.nan_to_num(x).clip(-1, 1).astype(np.float32, copy=False), final)
                    if heard is None:
                        return self.reply(413, {"error": f"a session holds at most {MAX_SECONDS // 60} minutes"})
                    service.wake.set()
                    return self.reply(200, {"heard": round(heard, 3)})
            except (ValueError, KeyError) as e:
                return self.reply(400, {"error": str(e)})
            self.reply(404, {"error": "not found"})

        def do_DELETE(self):
            parts = [p for p in urlparse(self.path).path.split("/") if p]
            with service.lock:
                service.sessions.pop(parts[1] if len(parts) > 1 else "", None)
            self.reply(200, {"ok": True})
    return H


def described(models):
    """Each model with its file's sha256 and, for a release file, its release."""
    import release
    for m in models:
        m.setdefault("sha256", release.sha256(m["ckpt"]))
        if not m.get("release") and m["ckpt"].endswith(".safetensors"):
            meta = release.metadata(m["ckpt"])
            m["release"] = f'{meta.get("name", "model")}-v{meta.get("version", "1")}'
    return models


def models_from_dir(folder):
    """The release files in `folder` that its models.json lists with a matching sha256."""
    import release
    folder = os.path.abspath(os.path.expanduser(folder))
    manifest_path = os.path.join(folder, "models.json")
    if not os.path.exists(manifest_path):
        raise SystemExit(f"{folder} has no models.json (the release manifest)")
    manifest = json.load(open(manifest_path))
    if manifest.get("format") != release.FORMAT:
        raise SystemExit(f"{manifest_path} is not a {release.FORMAT} manifest")
    models = []
    listed = set()
    for e in manifest.get("models", []):
        path = os.path.join(folder, os.path.basename(e["file"]))
        listed.add(os.path.basename(path))
        if not os.path.exists(path):
            continue
        digest = release.sha256(path)
        if digest != e.get("sha256"):
            print(f"refused {e['file']}: its sha256 is {digest}, the manifest says {e.get('sha256')}", flush=True)
            continue
        models.append({"id": e["id"], "label": e.get("label", e["id"]), "ckpt": path, "sha256": digest,
                       "release": manifest.get("release"), "licence": e.get("licence"), "trained_on": e.get("trained_on")})
    for f in sorted(os.listdir(folder)):
        if f.endswith(".safetensors") and f not in listed:
            print(f"refused {f}: models.json doesn't list it", flush=True)
    if manifest.get("default") in [m["id"] for m in models]:
        models.sort(key=lambda m: m["id"] != manifest["default"])
    return models


def default_models():
    return models_from_dir(os.path.join(ROOT, "models"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sv = sub.add_parser("serve")
    sv.add_argument("--port", type=int, default=8830)
    sv.add_argument("--models", help="a JSON list of {id, label, ckpt, private, licence, trained_on, release}")
    sv.add_argument("--model-dir", help="a folder of downloaded release files and their models.json")
    a = ap.parse_args()
    if a.model_dir:
        models = models_from_dir(a.model_dir)
    else:
        models = json.load(open(a.models)) if a.models else default_models()
    if not models:
        raise SystemExit("no models to offer (see --model-dir or --models)")
    models = described(models)
    service = Service(models)
    httpd = ThreadingHTTPServer(("127.0.0.1", a.port), handler(service))
    print(f"map model service on http://127.0.0.1:{a.port}/ ({', '.join(m['label'] for m in models)})", flush=True)
    httpd.serve_forever()


if __name__ == "__main__":
    main()
