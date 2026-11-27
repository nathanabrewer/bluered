"""Release files for trained map makers: the network's weights and what is
needed to rebuild it, nothing from training.

    python3 -I runtime/release.py export CKPT OUT.safetensors --name NAME [--version V]
    python3 -I runtime/release.py check FILE.safetensors

A training checkpoint also holds the run's settings (data folders, options)
and its step and losses; a release file holds only the tensors, in the
safetensors format (plain numbers: loading one runs no code), with metadata:
the model's shape (size, mel bands, window frames, token limit, vocabulary),
the audio settings its spectrograms used, and a fingerprint of the token
vocabulary, so a runtime with different tokens refuses the file instead of
writing nonsense. `load()` reads a release file or a training checkpoint.
`check` loads a file, rebuilds the model and prints its metadata and sha256.
"""
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import prepare as P  # noqa: E402
import tokens as T  # noqa: E402

FORMAT = "bluered-map-maker/1"


def vocabulary_fingerprint():
    return hashlib.sha256("\n".join(T.NAMES).encode()).hexdigest()


def audio_settings():
    return {"sampleRate": P.SAMPLE_RATE, "hop": P.HOP, "nFft": P.N_FFT, "nMels": P.N_MELS, "fMin": P.FMIN, "fMax": P.FMAX,
            "window": T.WINDOW, "context": T.CONTEXT, "ticksPerSecond": T.TICKS}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def metadata(path):
    from safetensors import safe_open
    with safe_open(path, framework="pt") as f:
        return f.metadata() or {}


def export(ckpt, out, name, version="1"):
    import torch
    from safetensors.torch import save_file
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    tensors = {k: v.detach().contiguous().clone() for k, v in ck["model"].items()}
    meta = {"format": FORMAT, "name": name, "version": version, "config": json.dumps(ck["config"]),
            "audio": json.dumps(audio_settings()), "vocabulary": vocabulary_fingerprint(),
            "parameters": str(sum(v.numel() for v in tensors.values()))}
    save_file(tensors, out, metadata=meta)
    return meta


def load(path, device="cpu"):
    """A MapModel from a release file (.safetensors) or a training checkpoint."""
    import torch
    from model import MapModel
    if path.endswith(".safetensors"):
        from safetensors import safe_open
        from safetensors.torch import load_file
        with safe_open(path, framework="pt") as f:
            meta = f.metadata() or {}
        if meta.get("format") != FORMAT:
            raise ValueError(f"{os.path.basename(path)} is not a {FORMAT} file")
        if meta.get("vocabulary") != vocabulary_fingerprint():
            raise ValueError(f"{os.path.basename(path)} was made with other tokens than this runtime's tokens.py")
        if json.loads(meta["audio"]) != audio_settings():
            raise ValueError(f"{os.path.basename(path)} expects other audio settings than this runtime's")
        config, state = json.loads(meta["config"]), load_file(path)
    else:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        config, state = ck["config"], ck["model"]
    model = MapModel(config["size"], n_mels=config["n_mels"], frames=config["frames"], max_len=config["max_len"])
    model.load_state_dict(state)
    return model.to(device).eval()


def main():
    a = sys.argv[1:]
    if len(a) >= 3 and a[0] == "export" and "--name" in a:
        name = a[a.index("--name") + 1]
        version = a[a.index("--version") + 1] if "--version" in a else "1"
        meta = export(a[1], a[2], name, version)
        print(f"{a[2]}: {name} v{version}, {int(meta['parameters']):,} parameters, sha256 {sha256(a[2])}")
    elif len(a) == 2 and a[0] == "check":
        from safetensors import safe_open
        model = load(a[1])
        with safe_open(a[1], framework="pt") as f:
            meta = f.metadata()
        print(json.dumps({**meta, "config": json.loads(meta["config"]), "audio": json.loads(meta["audio"]),
                          "sha256": sha256(a[1]), "bytes": os.path.getsize(a[1]), "loaded": type(model).__name__}, indent=1))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
