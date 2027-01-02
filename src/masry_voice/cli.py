"""masry-voice — script in, finished Egyptian episode out."""
from __future__ import annotations
import argparse
import json
import os
import shutil
import sys
from . import __version__, episode
from .engines import build as build_engine


# what to install for each engine, because "pip install -r requirements.txt" does not cover them:
# requirements.txt carries torch and edge-tts, and the voicetut engine needs a backbone that is
# not on PyPI at all. A message that sends someone round the same loop is worse than no message.
INSTALL = {
    "tinyvoca": "  python3 -m pip install -r requirements.txt\n"
                "  bash scripts/setup_tinyvoca.sh      # the forked espeak-ng and the model",
    "edge": "  python3 -m pip install edge-tts",
    "voicetut": "  python3 -m pip install torch voicetut-tts\n"
                "  python3 -m pip install git+https://github.com/k2-fsa/OmniVoice.git   "
                "# the backbone, not on PyPI",
    "kemetone": "  python3 -m pip install torch --index-url https://download.pytorch.org/whl/cpu\n"
                "  python3 -m pip install kokoro soundfile espeakng-loader",
    "chatterbox": "  python3 -m pip install chatterbox-tts",
    "gemini": "  python3 -m pip install google-genai\n"
              "  export GEMINI_API_KEY=...   # your key, your quota",
}


def _engine(name: str):
    """Build an engine, and say what to install when one is missing."""
    try:
        return build_engine(name)
    except ModuleNotFoundError as e:
        raise SystemExit(
            f"the {name!r} engine needs the package {e.name!r}, which is not installed.\n"
            f"{INSTALL.get(name, '  python3 -m pip install -r requirements.txt')}")


def check_voice_map(engine_name: str, known, voices: dict[str, str]) -> None:
    """Refuse a voice the engine does not have, before a model is loaded and a line is spoken.

    `--voice-map elder` (no "=") used to map the elder to an empty voice name and `--voice
    nosuchvoice` to a name the model has never heard; both ended in a ValueError from inside
    torch's speaker-embedding lookup, twenty frames down. A name that is not in the engine's list
    is a typo, and a typo deserves a sentence with the list in it.
    """
    known = list(known or [])
    for speaker, voice in voices.items():
        if not voice:
            raise SystemExit(f"masry-voice: --voice-map {speaker!r} has no voice; "
                             f"write {speaker}=<voice>, one pair per comma")
        if known and voice not in known:
            raise SystemExit(f"masry-voice: {engine_name} has no voice {voice!r} "
                             f"(speaker {speaker!r}). Its voices are: {', '.join(known)}")


def _read_text_file(path: str) -> str:
    """Read a --text-file line, and say what went wrong instead of raising a traceback."""
    try:
        with open(path, encoding="utf-8-sig") as fh:   # a BOM is a file marker, not text
            return fh.read().strip()
    except UnicodeDecodeError:
        raise SystemExit(f"masry-voice: {path} is not UTF-8 text")
    except OSError as e:
        raise SystemExit(f"masry-voice: cannot read {path}: {e.strerror or e}")


def narrated_text(raw: str, source: str = "the file") -> str:
    """The lines a narrator would read, out of a file that may be a whole script.

    `say --text-file` used to hand the file to the engine as it stood, so the cue lines of a
    script (`[amb: bed_village_night 0.28]`, `#speaker: elder`) went to the model as text. The
    default engine reads a Latin run through an English phonemiser, and with no phonemiser data
    installed the first cue line ended the render in a FileNotFoundError about a directory
    nobody asked for. The parser is the thing that already knows what a cue is.
    """
    from .script import parse
    script = parse(raw)
    for warning in script.warnings:
        print(f"masry-voice: {warning}", file=sys.stderr)
    lines = [c.text for c in script.cues if c.kind == "line"]
    if raw.strip() and not lines:
        raise SystemExit(f"say: {source} has no narration lines to speak, only cue lines")
    return " ".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser("masry-voice", description="Egyptian Arabic episode renderer")
    p.add_argument("--version", action="version", version=f"masry-voice {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("render", help="render a script to a finished episode")
    r.add_argument("script")
    r.add_argument("-o", "--out", default="out/episode.wav")
    r.add_argument("--engine", default="tinyvoca", choices=["tinyvoca", "voicetut", "edge", "kemetone", "chatterbox", "gemini"])
    r.add_argument("--voice", default="arzcs_male", help="default voice for `narrator`")
    r.add_argument("--voice-map", default="", help="speaker=voice,speaker=voice")
    r.add_argument("--assets", default="assets/audio")
    r.add_argument("--timeline", default="", help="write the timeline as JSON here")
    r.add_argument("--lexicon", default="", help="pronunciation lexicon TSV (default lexicon/eg.tsv)")
    r.add_argument("--dialect", default="",
                   help="stack one dialect layer over the dictionary: cairo, saidi, bahrawi, "
                        "sinai, aswani, wahat (all drafts)")
    r.add_argument("--duck-db", type=float, default=None,
                   help="how far the bed drops under dialogue, in dB (default 25)")

    a = sub.add_parser("assets", help="build the CC0/synthesised ambience and effects")
    a.add_argument("--out", default="assets/audio")
    a.add_argument("--src", default="", help="directory of CC0 sources named <freesound-id>.wav; "
                                             "with it the verified recipes run instead of stand-ins")

    sy = sub.add_parser("say", help="one line of speech, no ambience — for a voice reply")
    sy.add_argument("--text", default="")
    sy.add_argument("--text-file", default="")
    sy.add_argument("-o", "--out", default="out/reply.wav")
    sy.add_argument("--engine", default="tinyvoca", choices=["tinyvoca", "voicetut", "edge", "kemetone", "chatterbox", "gemini"])
    sy.add_argument("--voice", default="arzcs_male")
    sy.add_argument("--lexicon", default="")
    sy.add_argument("--dialect", default="", help="stack a dialect layer over the dictionary")
    sy.add_argument("--speed", type=float, default=1.0,
                    help="pace: 1.0 as generated, 1.1 a touch quicker (default 1.0)")

    vc = sub.add_parser("voicecheck", help="measure whether one character keeps one voice")
    vc.add_argument("--engine", default="tinyvoca", choices=["tinyvoca", "voicetut", "edge", "kemetone", "chatterbox", "gemini"])
    vc.add_argument("--voice", default="arzcs_male")

    v = sub.add_parser("voices", help="list the voices the chosen engine can speak")
    v.add_argument("--engine", default="tinyvoca", choices=["tinyvoca", "voicetut", "edge", "kemetone", "chatterbox", "gemini"])

    args = p.parse_args(argv)
    if args.cmd == "assets":
        if not shutil.which("ffmpeg"):
            raise SystemExit("ffmpeg is required to build the ambience library "
                             "(Debian/Ubuntu: sudo apt install ffmpeg)")
        from .assets_build import build_all
        made = build_all(args.out, src_dir=args.src or None)
        print(f"built {len(made)} assets in {args.out}")
        return 0
    if args.cmd == "say":
        from .say import say as say_fn, write as say_write
        from . import lexicon
        if args.text:
            text = args.text
        elif args.text_file:
            text = narrated_text(_read_text_file(args.text_file), args.text_file)
        else:
            text = ""
        if not text:
            raise SystemExit("say: empty text (pass --text or --text-file)")
        wave = say_fn(_engine(args.engine), text, args.voice,
                      lexicon=lexicon.load(args.lexicon or None, dialect=args.dialect or None),
                      speed=args.speed)
        say_write(args.out, wave)
        print(f"wrote {args.out}  {len(wave)/24000:.2f}s  {args.voice}")
        return 0
    if args.cmd == "voicecheck":
        from .voicecheck import run as vcrun
        from . import lexicon
        vcrun(_engine(args.engine), args.voice, lexicon=lexicon.load())
        return 0
    if args.cmd == "voices":
        for name in _engine(args.engine).voices:
            print(name)
        return 0

    if not os.path.exists(args.script):
        p.error(f"script not found: {args.script}")
    try:
        with open(args.script, encoding="utf-8-sig") as fh:
            fh.read()
    except UnicodeDecodeError:
        raise SystemExit(f"masry-voice: {args.script} is not UTF-8 text "
                         f"(a script is plain text, not a document or an audio file)")
    except OSError as e:
        raise SystemExit(f"masry-voice: cannot read {args.script}: {e}")

    voices = {"narrator": args.voice}
    for pair in filter(None, args.voice_map.split(",")):
        k, _, v2 = pair.partition("=")
        voices[k.strip()] = v2.strip()
    engine = _engine(args.engine)
    check_voice_map(args.engine, getattr(engine, "voices", []), voices)
    _, timeline = episode.run(args.script, args.out, engine, voices, assets_dir=args.assets,
                              lexicon_path=args.lexicon or None, duck_db=args.duck_db,
                              dialect=args.dialect or None)
    if args.timeline:
        json.dump(timeline, open(args.timeline, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print(f"timeline -> {args.timeline}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
