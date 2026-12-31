# The ambience and effects library

25 files: 9 beds, 16 effects. Nothing is stored in this repository.

## Verified build

`assets/sfx-build.sh <SRC_DIR> <OUT_DIR>` is the script the library was built and checked with.
It is plain ffmpeg: no hand-edited audio, every level and fade written down, and a final pass that
measures each file with `ebur128` and moves it to its target loudness (beds -28 LUFS, effects
between -30 and -16 depending on the effect).

It needs the CC0 sources from the manifest, named `<freesound-id>.wav` at 48 kHz stereo, in
`SRC_DIR`. The manifest gives the page for each id.

```bash
python -m masry_voice.cli assets --src ~/sfx-src        # runs the script
```

## Stand-ins

Without sources, `python -m masry_voice.cli assets` writes 25 files with the same names and
lengths, generated from noise and sine sources. They keep the pipeline runnable offline and in CI.
They are not the verified files and their sha256 will not match the manifest. The CLI prints
"stand-in" for each.

## Checking you have the real ones

```python
import json, hashlib, pathlib
m = json.load(open("assets/manifest.json"))
for a in m["assets"]:
    p = pathlib.Path("assets/audio") / a["file"]
    if p.exists():
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        print(("ok  " if h == a["sha256"] else "diff"), a["file"])
```

## Missing pieces

Footsteps on gravel and wet ground are not in the library yet. Add a source to the manifest and a
recipe to `sfx-build.sh` and it sits next to `fx_footsteps_wood.wav`, with the same treatment as
`fx_footsteps_dirt`.
