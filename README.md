# bluered map makers

**bluered small, base and large** write rhythm-game maps from music. Given a song's
audio and a difficulty, they write a whole level: the moment, colour, lane, row and cut
direction of every target, plus bombs, walls and a note speed.

**Tidemark 2** is bluered base tuned further, so that it keeps the targets coming
through quiet music (see [Tidemark 2](#tidemark-2)).

These weights are offered for download under the terms in [Licence](#licence). They
are not open weights.

## Download

From the [bluered-v1 release](https://github.com/nathanabrewer/bluered/releases/tag/bluered-v1):

- [bluered-base-v1.safetensors](https://github.com/nathanabrewer/bluered/releases/download/bluered-v1/bluered-base-v1.safetensors) (245 MB): start here.
- [bluered-small-v1.safetensors](https://github.com/nathanabrewer/bluered/releases/download/bluered-v1/bluered-small-v1.safetensors) (106 MB).
- [bluered-large-v1.safetensors](https://github.com/nathanabrewer/bluered/releases/download/bluered-v1/bluered-large-v1.safetensors) (811 MB).
- [models.json](https://github.com/nathanabrewer/bluered/releases/download/bluered-v1/models.json) and [SHA256SUMS.txt](https://github.com/nathanabrewer/bluered/releases/download/bluered-v1/SHA256SUMS.txt).

From the [tidemark-2 release](https://github.com/nathanabrewer/bluered/releases/tag/tidemark-2):

- [tidemark-2.safetensors](https://github.com/nathanabrewer/bluered/releases/download/tidemark-2/tidemark-2.safetensors) (245 MB).
- [models.json](https://github.com/nathanabrewer/bluered/releases/download/tidemark-2/models.json), [SHA256SUMS.txt](https://github.com/nathanabrewer/bluered/releases/download/tidemark-2/SHA256SUMS.txt) and [CREDITS.md](release/tidemark-2/CREDITS.md), the community maps it was tuned on.

## The files

| File | Parameters | Size | SHA-256 |
|---|---|---|---|
| `bluered-small-v1.safetensors` | 26.5 M | 106 MB | `1f078f5e8aefb8c94eaa12b05ca1bb5c9af397c78cc6e9da863e9e22eecf8312` |
| `bluered-base-v1.safetensors` | 61.3 M | 245 MB | `3abc55016cb8dca182999f9af82b55e17ce776c42e0ac4369fe8d04bc211ef3c` |
| `bluered-large-v1.safetensors` | 202.7 M | 811 MB | `e2495385951dc3a08cda00800fc96f886c091423f51acfea007b94710cedb90a` |

- `SHA256SUMS.txt` lists the same hashes in `sha256sum` format.
- `models.json` describes the three for apps that download one: id, label, file, size,
  sha256, download address, licence and what each was trained on.
- Each file is in the safetensors format: plain tensors, so loading one runs no code.
- Its metadata gives:
  - the format (`bluered-map-maker/1`);
  - the model's shape;
  - the audio settings its spectrograms use;
  - a fingerprint of the token vocabulary, so a runtime with different tokens refuses
    the file.
- The files hold no maps, no audio and nothing from training except the network itself.

**Which one:** base is the one to start with. It scores as well as large at a third of
the size, and writes a minute of map in about 15 s on an Apple M1 Max.

## What goes in, what comes out

- **In:** mono audio at 24 kHz, as a log-mel spectrogram: 96 bands from 20 Hz to 12 kHz,
  a 2048-point FFT and a 10 ms hop. It is read in 8-second windows.
- **Out:** a sequence of tokens, in 10 ms steps:
  - first, a predicted note speed;
  - targets: colour 0 or 1, lane 0-3, row 0-2 and cut direction 0-8 (8 is any direction);
  - bombs: lane and row;
  - walls: lane, width, row, height and duration;
  - lane rotation, on 360° and 90° levels.
- **Asked for:** a difficulty (Easy, Normal, Hard, Expert or Expert+) and a characteristic
  (Standard, one-handed, No Arrows, 360°, 90° or Legacy).
- **How it writes:** window by window. The first 2 seconds of each window carry the
  targets already written, so the map flows on from one window into the next.
- **Sampling:** temperature 0.9 and top-p 0.95, with playability guard rails:
  - a minimum time between one hand's targets, by difficulty;
  - at most one wall a second;
  - bombs only when both hands are free.
- **Live:** it also writes while the music arrives, in short hops a little behind it
  (see [The local service](#the-local-service)).

## The models

All three are encoder-decoder transformers: an audio encoder over the spectrogram
window and a token decoder that writes the map.

| | Layers (encoder + decoder) | Width | Heads | Trained |
|---|---|---|---|---|
| bluered small | 6 + 6 | 384 | 6 | 20 min on one RTX 4090 |
| bluered base | 8 + 8 | 512 | 8 | 180 min: 68 on one RTX 4090, then 112 on one A100 80 GB, resumed |
| bluered large | 12 + 12 | 768 | 12 | 165 min on one H100 |

## What they learned from

- **The maps:** made by community mappers for their songs. Only curated or ranked maps,
  or maps by verified mappers rated 80 % or better, were used, and maps made by AI were
  left out.
  - bluered base learned from 30,615 maps and bluered large from 30,593.
  - bluered small learned from those of 5,145 songs, the best-rated first.
- **Held out:** 16 songs with maps by expert community mappers were held out from all
  training. The scores below are on them.
- **Ownership:** the songs belong to their artists and the maps to their mappers. Neither
  is included in these files.

## How well they do

The scores are on the 16 held-out songs, at Expert and Expert+, so 32 maps each. Each
generated map is scored against the community mapper's map of the same song.
- **Timing F1:** targets at the right moments, within 30 ms.
- **Colour F1:** the right moment and the right hand.

| | Timing F1 | Colour F1 |
|---|---|---|
| bluered base | 0.66 | 0.42 |
| bluered large | 0.64 | 0.40 |
| bluered small | 0.37 | 0.21 |
| InfernoSaber v2, an open-source map maker, given each real map's note density | 0.53 | 0.32 |

- **What the scores mean:** they reward matching one mapper's choices. A map can differ
  and still be good, so look at the maps too.
- **Weakest:** placement and cut direction. bluered base agrees with the mapper on about
  18 % of lanes and rows and 20 % of cut directions.
- **Flow:** by every flow rule tried, the maps are as clean as the mappers' (0 to 0.2
  flow breaks per 100 swings), but more monotone: more straight back-and-forth, fewer
  90° turns.

## Tidemark 2

- **What it is:** bluered base, the same network and file size, tuned further for 3,400
  steps. It runs with the same runtime and takes the same requests.
- **What it was tuned on:** 80 level charts from 29 best-rated community maps, chosen
  because they keep targets coming whenever the music plays. The list and the rule are
  in [CREDITS.md](release/tidemark-2/CREDITS.md). None of the 16 held-out songs is among
  them.
- **How:** each training window's audio was played at a random loudness, from about
  13 dB quieter to 2 dB louder. A window where the chart left the playing music without
  targets was drawn again.
- **Why:** bluered base, and an earlier tuning without the loudness step, sometimes went
  quiet for long stretches when the music was quiet. Measured on 55 songs outside the
  training data, at all 5 levels (275 maps), with the two settings below off: a map counts as
  leaving the music bare when under 80 % of the audible music has a target within a
  second, or when it goes silent for more than 20 s.
  - Tidemark 2 left the music bare in 5 of the 275 maps; the earlier tuning in 23.
  - At Easy and Expert+, the two levels where bluered base was measured too, bluered
    base left it bare in 4 of 110 maps and Tidemark 2 in 2.
- **Scores** on the 16 held-out songs at Expert and Expert+ (32 maps), counted as in the
  table above: timing F1 0.70 and colour F1 0.45, where bluered base has 0.66 and 0.42.
  - Level by level, against bluered base on the same machine, timing F1 rose by 0.07 at
    Easy, 0.06 at Normal, 0.02 at Hard and 0.05 at Expert+. The Normal and Expert+
    gains hold across the songs (their 95 % intervals stay above zero); the Easy and Hard
    gains are within the spread between songs.
  - These scores were taken with the runtime's two settings against long silences on
    (see [Quiet songs and long rests](#quiet-songs-and-long-rests)); the bare-music counts
    above were taken with both off.
- **Still weak:** passages of sustained sound with few beats (some intros, breakdowns and
  outros) can still get rests of 12 to 17 seconds, even with the rest guard.

## Limitations

- **Song structure:** the models hear 8 seconds at a time with 2 seconds of the map
  before it, so they know nothing of a song's larger shape: builds, drops, the second
  chorus.
- **Live:** hops write with less of the future in hand. The shorter the lookahead, the
  more the model reads the missing music as the song ending.
- **Not yet:** lights, chains, arcs and difficulty-specific styles beyond what the
  difficulty token gives.
- **Feel:** the scores are against held-out maps, but players have not yet tested the
  maps at any scale.

## Quiet songs and long rests

Two settings, both on by default, keep a model from going silent while the music plays.

- **Level:** the songs the models learned from are mastered loud. A much quieter
  recording (a quiet master, a live or DJ recording with headroom) looks like
  near-silence to them, and they can write next to nothing for it. With `raise`, a
  song whose loud passages are quieter than any training song's is first brought to
  the usual training level, as a gain on its audio would; louder songs are left as they
  are. `all` brings every song to that level; `none` leaves every song as it is.
- **Rest guard:** each window starts from the targets of its first 2 seconds only, so
  after a rest the next window starts cold, and over quiet music a model can stay silent
  window after window. With the guard, once no target has come for 10 s and the music
  is audible (within about 17 dB of the song's loud passages), the next window has to
  write at least one. Mappers' own maps leave at most about 15-20 s without a target
  over audible music, and most leave none.
- **Where:** `generate.py --level raise|all|none` and `--no-rest-guard`; the service's
  `level` and `restGuard` in `POST /sessions`. While a song streams in, the service
  measures its level from the audio received so far, after the first 10 seconds.
- **On the held-out songs** the scores change by less than 0.01 either way: they are
  mastered loud already, and their maps rarely rest.

## Run it

Python 3.10 or newer. The runtime is in `runtime/`. Any machine works: CPU, Apple
silicon (MPS) or CUDA. ffmpeg, if installed, converts songs to Ogg Vorbis for the map
folder.

    pip install -r runtime/requirements.txt
    # put the downloaded files and models.json in models/, then:
    # a map folder (Info.dat, the level and the song) for one song:
    python3 -I runtime/generate.py --ckpt models/bluered-base-v1.safetensors --audio song.mp3 \
        --title "Title" --artist "Artist" --diff ExpertPlus
    # Tidemark 2 is its own release: keep its file and its models.json in a folder of
    # their own, such as tidemark-2/, and pass --ckpt tidemark-2/tidemark-2.safetensors,
    # or --model-dir tidemark-2 to the service below.
    # the local service for apps and web pages on the same computer:
    python3 -I runtime/live.py serve
    # check the live writer against generate.py with one song (a few minutes):
    python3 -I -B tests/test_live.py models/bluered-base-v1.safetensors song.mp3

The service offers the files in `models/` (or `--model-dir FOLDER`) that the release's
`models.json` lists. It checks each file against the manifest's sha256 before offering
it, and refuses one that differs or that the manifest doesn't list.

## The local service

`live.py serve` listens on `http://127.0.0.1:8830` only, and answers pages served from
the same computer.

| Request | Answer |
|---|---|
| `GET /health` | `{sampleRate, models: [{id, label, private, sha256, release, licence, trained_on}], default, multiRank: true}` |
| `POST /sessions` `{model, rank (0 Easy to 4 Expert+) or ranks: [r, ...], mode: "file" or "live", hop, lookahead, level, restGuard}` | a session `{id, ...}` |
| `POST /sessions/ID/file[?name=song.mp3]`, the song file's bytes (file mode) | `{heard, sampleRate, decoder}`: decoded and analysed as in training, so the map is the same whichever app sends it |
| `POST /sessions/ID/audio[?final=1]`, mono float32 samples at `sampleRate` (live, or file mode without a file) | `{heard}`, at once: the samples are queued for the writer |
| `GET /sessions/ID?since=N[&since_<rank>=N][&wait=S]` | `{heard, written (seconds), njs, bpm, stepSeconds, objects from N on, next, done, error, ranks, stepSecondsPerRank, levels}` |
| `DELETE /sessions/ID` | the session ends |

- **Objects:** each is `{t (seconds), kind: note, bomb or wall, x, y}`, plus `c, d` for
  targets and `w, h, dur` for walls.
- **File mode:** writes 6-second windows, the same map as `generate.py`.
- **Live mode:** writes `hop` seconds (0.25-6) once it has heard `lookahead` seconds past
  them, with hop + lookahead at most 6.
- **Several difficulties in one session:** `ranks: [1, 3, 4]` (each 0-4, once) writes all
  of them from the same audio. The song's spectrogram is made once and each hop's window
  is encoded once; every rank's decoder writes from that, in turn, with the seed a
  session of that rank alone would use, so each rank's map is exactly the one a
  one-rank session writes from the same audio. With `rank` as well, it has to be the
  first of `ranks`.
- **Reading several ranks:** the session's own fields (`written`, `njs`, `objects`, `next`)
  are its first rank's, as for a one-rank session, so a client that knows only `rank`
  reads it as before. `levels` has every rank:

  ```
  "levels": {"1": {"written": 12.0, "objects": [...], "next": 40, "njs": 12},
             "3": {"written": 12.0, "objects": [...], "next": 61, "njs": 14}, ...}
  ```

  A rank's `objects` start at `since_<rank>=N` (`?since_1=40&since_3=61`), or at its entry
  in `since=40,61,...` (one per rank, in the order of `ranks`); from 0 otherwise. `since=N`
  alone reads the first rank from N, as before.
- **Timing:** `stepSeconds` is the last step for all ranks together, the shared encoding
  included; `stepSecondsPerRank` (`{"1": 0.12, ...}`) is each rank's own writing in it.
- **Audio in:** an audio request is answered as soon as its samples are queued, never
  waiting for a step; the writer adds them to the spectrogram before its next step.
  `heard` counts every sample received.
- **Reading as soon as a hop is written:** a read answers at once with what is written so
  far. With `wait=S` (up to 10 s) it first waits until the writer has taken in all the
  audio sent before the read and written as far as that audio allows (or the song is
  done), so a client can send a second of audio, read with `wait=1` and get that second's
  hop the moment it exists.
- **Speed:** on an Apple M1 Max, bluered base takes 0.1 to 0.6 s per 1-second hop. Three
  ranks (1, 3 and 4) in one session took 0.24 to 0.33 s per hop at the median and at most
  0.94 s, on a busy machine (load 60 to 130 on 10 cores).
- **What a live app needs to allow:** a target must exist before an app shows it, so the
  delay between music in and music out has to cover the hop, the lookahead, the step's
  work and the app's own view ahead.

## Licence

- **The weights:** the [bluered weights licence, version 1](WEIGHTS-LICENSE.md). In
  short, personal, non-commercial use on your own devices; no redistribution, so link
  to the release page instead; the maps you make are yours.
- **The code:** MIT (`LICENSE`).

## Credits

InfernoSaber is by fred-brenner (MIT licence). It is used here only as the comparison in
the table above.
