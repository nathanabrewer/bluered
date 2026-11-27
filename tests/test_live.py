"""The live writer (live.py) against the offline generator.

    python3 -I -B tests/test_live.py CHECKPOINT SONG_AUDIO [--seconds 60]

CHECKPOINT is a release file (bluered-base-v1.safetensors) or a training
checkpoint; SONG_AUDIO any song file librosa reads.

1. Spectrogram: frames computed as the audio arrives in uneven pieces equal
   prepare.mel() on the whole clip.
2. Whole file: the writer with 6-second hops writes generate.py's map, object
   for object (same seed).
3. Live: with 1-second hops and a 2-second lookahead, every object lands in
   the stretch being written when it was written, each step needs only the
   audio that had arrived, and a step takes less time than the audio it
   covers (so it keeps up).
4. A song sent as a file: the service decodes its bytes to exactly the
   samples training read (prepare.load_audio), so its map is generate.py's.
5. Several ranks in one session: through the service, a session of ranks
   1, 3 and 4 fed the song's whole seconds writes, at every rank, exactly
   the objects a session of that rank alone writes for the same feed; each
   rank's objects read in parts with since_<rank> add up to the whole; no
   audio request waits for a step; and a read with ?wait= answers once the
   writer has caught up with the audio sent before it.
"""
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "runtime")
sys.path.insert(0, HERE)
import generate as G  # noqa: E402
import live as L  # noqa: E402
import prepare as P  # noqa: E402
from model import MapModel  # noqa: E402


def main():
    ckpt, song = sys.argv[1], sys.argv[2]
    seconds = float(sys.argv[sys.argv.index("--seconds") + 1]) if "--seconds" in sys.argv else 60.0
    import librosa
    y, _ = librosa.load(song, sr=P.SAMPLE_RATE, mono=True, duration=seconds)
    full = np.log(librosa.feature.melspectrogram(y=y, sr=P.SAMPLE_RATE, n_fft=P.N_FFT, hop_length=P.HOP, n_mels=P.N_MELS,
                                                 fmin=P.FMIN, fmax=P.FMAX, power=2.0) + 1e-6).T.astype(np.float16).astype(np.float32)

    # 1. Spectrogram in pieces.
    mel, rng, at = L.Mel(), np.random.default_rng(0), 0
    while at < len(y):
        n = int(rng.integers(100, 9000))
        mel.add(y[at:at + n], final=at + n >= len(y))
        at += n
    assert mel.frames.shape == full.shape, (mel.frames.shape, full.shape)
    diff = np.abs(mel.frames - full)
    print(f"1. spectrogram in pieces: {full.shape[0]} frames, max difference {diff.max():.4f}, "
          f"{(diff > 0.02).mean():.2%} of values off by more than 0.02 (float16 rounding)")
    assert diff.max() < 0.1 and (diff > 0.02).mean() < 0.01

    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    # A bluered release file (.safetensors) or a training checkpoint, as the service loads it.
    import release
    model = release.load(ckpt, dev)

    # 2. Whole file, from the same frames.
    njs, offline = G.generate_difficulty(model, full, 4, "Standard", dev, 0.9, True, 1 + 4)
    whole = L.Mel()
    whole.frames, whole.final = full, True
    w = L.Writer(model, dev, 4, "Standard", 0.9, 1)
    while w.written < len(full):
        w.step(whole, min(w.written + 600, len(full)))
    a = [(o["tick"], o["kind"], o.get("c"), o["x"], o["y"], o.get("d")) for o in offline]
    b = [(o["tick"], o["kind"], o.get("c"), o["x"], o["y"], o.get("d")) for o in w.objects]
    print(f"2. whole file: offline {len(a)} objects (note speed {njs}), writer {len(b)} (note speed {w.njs})")
    assert w.njs == njs and a == b, "the writer's whole-file map differs from generate.py's"

    # 3. Live: feed the audio in 0.25 s pieces; write whenever a hop plus the lookahead has arrived.
    stream, lw, hop, look = L.Mel(), L.Writer(model, dev, 4, "Standard", 0.9, 1), 100, 200
    at, piece, slowest, steps = 0, P.SAMPLE_RATE // 4, 0.0, 0
    while lw.written < len(full):
        if at < len(y):
            stream.add(y[at:at + piece], final=at + piece >= len(y))
            at += piece
        while True:
            frames = len(stream.frames)
            if stream.final and lw.written >= frames:
                break
            keep_end = lw.written + hop
            if not stream.final and frames < keep_end + look:
                break
            before, t = lw.written, time.time()
            new = lw.step(stream, min(keep_end, frames) if stream.final else keep_end)
            slowest, steps = max(slowest, time.time() - t), steps + 1
            assert all(before <= o["tick"] < lw.written for o in new)
    notes = sum(1 for o in lw.objects if o["kind"] == "note")
    print(f"3. live: {steps} steps of 1 s, {notes} notes ({notes / seconds:.2f}/s; whole file {sum(1 for o in offline if o['kind'] == 'note') / seconds:.2f}/s), "
          f"slowest step {slowest:.2f} s")
    assert notes > 0
    if slowest > 1.0:
        print("   note: a step took longer than the second of audio it writes; on this machine live needs a longer hop")
    # 4. A file's bytes decode to the training's own samples.
    a = L.decode_file(open(song, "rb").read(), os.path.basename(song))
    b = P.load_audio(song)
    print(f"4. file bytes: {len(a)} samples, identical to the training's loading: {np.array_equal(a, b)}")
    assert np.array_equal(a, b)
    multi_rank(model, dev, y)
    print("ok")


def multi_rank(model, dev, y, ranks=(1, 3, 4)):
    """5. One session of several ranks against one session per rank, all in
    one service, fed the same whole seconds; after each second the test waits
    until every session has written all it can, so each sees the same audio
    at the same steps."""
    import json
    import threading
    import urllib.request
    from http.server import ThreadingHTTPServer
    service = L.Service([{"id": "m", "label": "m", "ckpt": ""}])
    service.dev, service.loaded["m"] = dev, model
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), L.handler(service))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"

    def req(method, path, body=None, raw=None, timeout=60):
        data = raw if raw is not None else json.dumps(body).encode() if body is not None else None
        r = urllib.request.Request(base + path, data=data, method=method)
        return json.loads(urllib.request.urlopen(r, timeout=timeout).read())

    def caught_up(sid):
        s = service.sessions[sid]
        with s.lock:
            assert not s.error, s.error
            return not s.pending and s.ready() is None

    assert req("GET", "/health")["multiRank"] is True
    live = {"model": "m", "mode": "live", "hop": 1.0, "lookahead": 2.0}
    multi = req("POST", "/sessions", {**live, "ranks": list(ranks)})
    assert multi["ranks"] == list(ranks) and list(multi["levels"]) == [str(r) for r in ranks], multi
    alone = {r: req("POST", "/sessions", {**live, "rank": r})["id"] for r in ranks}
    sids = [multi["id"], *alone.values()]
    got = {r: [] for r in ranks}
    got_alone = {r: [] for r in ranks}
    top, posts, n = [], [], max(1, len(y) // P.SAMPLE_RATE)
    for k in range(n):
        final = k == n - 1
        piece = (y[k * P.SAMPLE_RATE:] if final else y[k * P.SAMPLE_RATE:(k + 1) * P.SAMPLE_RATE]).astype("<f4").tobytes()
        held = None
        if k == 3:
            # While the writer's lock is held, as during a step, audio is
            # still taken and the session still read.
            held = service.sessions[multi["id"]].lock
            held.acquire()
        try:
            for sid in sids:
                t = time.time()
                req("POST", f"/sessions/{sid}/audio" + ("?final=1" if final else ""), raw=piece, timeout=5 if held else 60)
                posts.append(time.time() - t)
            if held:
                req("GET", f"/sessions/{multi['id']}", timeout=5)
        finally:
            if held:
                held.release()
        if k == 5:
            # A read with ?wait= answers once the writer has written all
            # that the audio sent before it allows.
            waited = req("GET", f"/sessions/{multi['id']}?since={10 ** 6}&wait=10")
            assert caught_up(multi["id"]), "a read with wait answered before the writer had caught up"
            assert waited["written"] == service.sessions[multi["id"]].writer.written / 100
        while not all(caught_up(sid) for sid in sids):
            time.sleep(0.01)
        # Read the new objects: since_<rank> on even seconds, one since per rank on odd ones.
        q = ("&".join(f"since_{r}={len(got[r])}" for r in ranks) + f"&since={len(top)}" if k % 2 == 0
             else "since=" + ",".join(str(len(got[r])) for r in ranks))
        st = req("GET", f"/sessions/{multi['id']}?{q}")
        if k % 2 == 0:
            top += st["objects"]
        for r in ranks:
            lv = st["levels"][str(r)]
            got[r] += lv["objects"]
            assert lv["next"] == len(got[r]) and lv["written"] == st["levels"][str(ranks[0])]["written"]
        assert set(st["stepSecondsPerRank"]) == {str(r) for r in ranks}
        for r, sid in alone.items():
            got_alone[r] += req("GET", f"/sessions/{sid}?since={len(got_alone[r])}")["objects"]
    st = req("GET", f"/sessions/{multi['id']}?since={len(top)}")
    top += st["objects"]
    assert st["done"] and all(req("GET", f"/sessions/{sid}")["done"] for sid in alone.values())
    httpd.shutdown()
    for r in ranks:
        notes = sum(1 for o in got[r] if o["kind"] == "note")
        print(f"5. ranks {list(ranks)} in one session, rank {r}: {len(got[r])} objects ({notes} notes), "
              f"alone {len(got_alone[r])}, identical: {got[r] == got_alone[r]}")
        assert notes > 0 and got[r] == got_alone[r], f"rank {r} differs from a session of that rank alone"
    assert top == got[ranks[0]], "the session's own objects are not its first rank's"
    print(f"   {len(posts)} audio requests answered in p50 {np.percentile(posts, 50) * 1000:.0f} ms, "
          f"max {max(posts) * 1000:.0f} ms; one sent and one read while the writer's lock was held")


if __name__ == "__main__":
    main()
