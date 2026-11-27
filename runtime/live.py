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

The service (127.0.0.1 only; answers pages served from this computer):

    GET    /health               models, sample rate, defaults
    POST   /sessions             {model, rank 0-4, char, mode "live"|"file",
                                  hop, lookahead (seconds), temperature, seed}
    POST   /sessions/ID/audio    mono float32 samples at the sample rate
                                  (little-endian); ?final=1 with the last part
    POST   /sessions/ID/file     (file mode) the song file itself, as bytes;
                                  ?name=song.mp3 tells its type. Decoded and
                                  analysed exactly as training read songs, so
                                  the map doesn't depend on the client's
                                  decoder; it writes generate.py's map
    GET    /sessions/ID?since=N  heard, written (seconds), note speed, tempo,
                                  the objects from index N on, done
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
MAX_SECONDS = 20 * 60          # a session holds at most this much audio
MAX_FILE_BYTES = 128 * 1024 * 1024   # the headsets' song size limit
AUDIO_TYPES = {".mp3", ".ogg", ".egg", ".wav", ".flac", ".m4a", ".aac", ".opus"}
IDLE_SECONDS = 15 * 60         # sessions nobody reads for this long are dropped


class Mel:
    """Log-mel frames of audio that arrives in pieces, equal to prepare.mel()
    on the whole file: frame k is centred on sample k * HOP (librosa's
    center=True with zero padding), and a frame is computed once the samples
    its window needs have arrived (or the audio has ended)."""

    def __init__(self):
        import librosa
        self.fb = librosa.filters.mel(sr=SR, n_fft=N_FFT, n_mels=P.N_MELS, fmin=P.FMIN, fmax=P.FMAX).astype(np.float32)
        self.win = np.hanning(N_FFT + 1)[:-1].astype(np.float32)   # periodic Hann, as librosa's "hann"
        self.samples = np.zeros(0, np.float32)
        self.frames = np.zeros((0, P.N_MELS), np.float32)
        self.final = False

    @property
    def seconds(self):
        return len(self.samples) / SR

    def add(self, x, final=False):
        if len(x):
            self.samples = np.concatenate([self.samples, np.asarray(x, np.float32)])
        self.final = self.final or final
        self._compute()

    def _compute(self):
        half, n = N_FFT // 2, len(self.samples)
        end = 1 + n // HOP if self.final else (max(0, (n - half) // HOP + 1) if n >= half else 0)
        k0 = len(self.frames)
        if end <= k0:
            return
        s0, s1 = k0 * HOP - half, (end - 1) * HOP + half
        seg = np.zeros(s1 - s0, np.float32)
        a, b = max(s0, 0), min(s1, n)
        seg[a - s0:b - s0] = self.samples[a:b]
        idx = np.arange(N_FFT)[None, :] + HOP * np.arange(end - k0)[:, None]
        spec = np.abs(np.fft.rfft(seg[idx] * self.win, axis=1)) ** 2
        logmel = np.log(spec @ self.fb.T + 1e-6).astype(np.float16).astype(np.float32)
        self.frames = np.concatenate([self.frames, logmel])

    def set_whole(self, y):
        """A whole song at once: the training's own analysis (prepare.mel_of)."""
        self.samples = np.asarray(y, np.float32)
        self.frames = P.mel_of(self.samples)[0].astype(np.float32)
        self.final = True

    def window(self, start):
        return G.window_mel(self.frames, start)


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

    def __init__(self, model, dev, rank=4, char="Standard", temperature=0.9, seed=1, rules=True):
        import torch
        self.model, self.dev, self.rank, self.char = model, dev, rank, char
        self.temperature, self.rules = temperature, rules
        self.C = G.classes(torch.device("cpu"))
        self.gen = torch.Generator().manual_seed(seed + rank)
        self.njs, self.objects, self.hands, self.lasts, self.rot = None, [], {}, {}, 0.0
        self.written = 0                  # ticks: everything before this is final
        self.cells = {}                   # (colour, lane, row) -> last tick, for the repeat filter
        self.seen = set()

    def step(self, mel, keep_end):
        """Write [written, keep_end) from `mel` (frames that exist so far;
        later ones read as silence). Returns the new objects."""
        import torch
        if self.njs is None:
            self.njs = G.predict_njs(self.model, mel.frames, self.rank, self.char, self.dev, self.C)
        start = self.written - CTX
        keep_end = min(keep_end, start + WINDOW)
        context = [o for o in self.objects if start <= o["tick"] < start + CTX]
        if context:
            prefix, _ = T.encode_window([(o["tick"], o["order"], o["toks"], o["rot"]) for o in context], start, self.rank, self.char, self.njs)
            prefix = prefix[:-1]
        else:
            prefix = T.header(self.rank, self.char, self.njs, self.rot) + [T.SEP]
        rules = G.make_allow(self.C, len(prefix), start, self.hands, self.rules, self.rank, self.lasts)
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
            out = self.model.generate(torch.tensor(mel.window(start), device=self.dev), prefix,
                                      temperature=self.temperature, allow=allow)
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


class Session:
    def __init__(self, sid, model_id, writer, mode, hop, lookahead):
        self.id, self.model_id, self.writer, self.mode = sid, model_id, writer, mode
        self.hop = int(round(hop * T.TICKS))
        self.lookahead = int(round(lookahead * T.TICKS))
        self.mel, self.lock = Mel(), threading.Lock()
        self.objects, self.error, self.bpm, self.touched = [], None, None, time.time()
        self.step_seconds = 0.0
        self.tempo_asked = False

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
        rank = int(req.get("rank", 4))
        if not 0 <= rank <= 4:
            raise ValueError("rank is 0 (Easy) to 4 (Expert+)")
        with self.lock:
            writer = Writer(self.model(mid), self.dev, rank, req.get("char", "Standard"),
                            float(req.get("temperature", 0.9)), int(req.get("seed", 1)))
            s = Session(uuid.uuid4().hex[:12], mid, writer, mode, hop, lookahead)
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
                    keep_end = s.ready()
                    if keep_end is None:
                        continue
                    try:
                        t0 = time.time()
                        new = s.writer.step(s.mel, keep_end)
                        s.step_seconds = time.time() - t0
                        s.objects.extend(public(o) for o in new)
                        if not s.tempo_asked and (s.mel.final or s.mel.seconds >= 20):
                            # The tempo only drives the stage's pulse; it is worked out
                            # beside the writing, never in its way.
                            s.tempo_asked = True
                            clip = s.mel.samples[-SR * 60:].copy()
                            threading.Thread(target=lambda s=s, clip=clip: setattr(s, "bpm", tempo(clip)), daemon=True).start()
                    except Exception as e:  # noqa: BLE001 - reported to the page
                        s.error = f"{type(e).__name__}: {e}"
                    busy = True
            if not busy:
                self.wake.wait(0.05)
                self.wake.clear()

    def status(self, s, since):
        return {"id": s.id, "model": s.model_id, "mode": s.mode, "heard": round(s.mel.seconds, 3),
                "written": round(s.writer.written / T.TICKS, 3), "njs": s.writer.njs, "bpm": s.bpm,
                "stepSeconds": round(s.step_seconds, 3), "objects": s.objects[since:], "next": len(s.objects),
                "done": s.done, "error": s.error}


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
                    for m in service.models], "default": service.models[0]["id"], "ranks": G.NAMES})
            if parts[:1] == ["sessions"]:
                s = self.session(parts)
                if not s:
                    return self.reply(404, {"error": "no such session"})
                since = int(parse_qs(u.query).get("since", ["0"])[0] or 0)
                with s.lock:
                    return self.reply(200, service.status(s, max(0, since)))
            self.reply(404, {"error": "not found"})

        def do_POST(self):
            u = urlparse(self.path)
            parts = [p for p in u.path.split("/") if p]
            try:
                if parts == ["sessions"]:
                    s = service.create(json.loads(self.body() or b"{}"))
                    return self.reply(200, service.status(s, 0))
                if len(parts) == 3 and parts[0] == "sessions" and parts[2] == "file":
                    s = self.session(parts)
                    if not s:
                        return self.reply(404, {"error": "no such session"})
                    if s.mode != "file":
                        return self.reply(400, {"error": "send a file only to a file-mode session; live sessions take samples"})
                    n = int(self.headers.get("Content-Length", "0") or 0)
                    if n <= 0 or n > MAX_FILE_BYTES:
                        return self.reply(413, {"error": f"song files can be up to {MAX_FILE_BYTES // 1048576} MiB"})
                    if s.mel.seconds > 0:
                        return self.reply(409, {"error": "this session has its audio already"})
                    import librosa
                    y = decode_file(self.rfile.read(n), parse_qs(u.query).get("name", [""])[0])
                    if len(y) / SR > MAX_SECONDS:
                        return self.reply(413, {"error": f"a session holds at most {MAX_SECONDS // 60} minutes"})
                    with s.lock:
                        s.mel.set_whole(y)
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
                    with s.lock:
                        if s.mel.seconds + len(x) / SR > MAX_SECONDS:
                            return self.reply(413, {"error": f"a session holds at most {MAX_SECONDS // 60} minutes"})
                        s.mel.add(np.nan_to_num(x).clip(-1, 1), final)
                    service.wake.set()
                    return self.reply(200, {"heard": round(s.mel.seconds, 3)})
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
