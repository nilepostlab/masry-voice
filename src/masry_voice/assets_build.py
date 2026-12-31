"""Build the ambience and effects library from assets/manifest.json.

Nothing audio is stored in this repository. Every file is either
  * rebuilt from the CC0 sources the manifest names, by running assets/sfx-build.sh, or
  * synthesised locally with ffmpeg, for the assets the manifest marks "synthesised".

Nothing here downloads the sampled sources: Freesound needs an account, so the ids and pages in
docs/assets.md are fetched by hand and passed with --src. With no sources every asset is
synthesised to the same length and character, so the pipeline runs end to end offline, and each
line says "stand-in" because the sha256 will not match the manifest.
"""
from __future__ import annotations
import json
import os
import subprocess

from . import paths

HERE = os.path.dirname(os.path.abspath(__file__))
MANIFEST = str(paths.find("assets", "manifest.json") or paths.CHECKOUT / "assets" / "manifest.json")


def _ff(*args):
    subprocess.run(["ffmpeg", "-y", "-v", "error", *args], check=True)


def _noise(dur, out, kind="pink", lowpass=None, highpass=None, tremolo=None, volume=1.0):
    filt = [f"anoisesrc=d={dur}:c={kind}:a=0.35"]
    if highpass:
        filt.append(f"highpass=f={highpass}")
    if lowpass:
        filt.append(f"lowpass=f={lowpass}")
    if tremolo:
        filt.append(f"tremolo=f={max(0.1, float(tremolo[0]))}:d={tremolo[1]}")
    filt.append(f"volume={volume}")
    filt.append("afade=t=in:d=0.8")
    filt.append(f"afade=t=out:st={max(0, dur - 1.0)}:d=1.0")
    _ff("-f", "lavfi", "-i", ",".join(filt), "-ar", "48000", "-ac", "2", out)


def _tone(freq, dur, out, volume=0.2, fade=0.2):
    _ff("-f", "lavfi", "-i", f"sine=f={freq}:d={dur}",
        "-af", f"volume={volume},afade=t=in:d={fade},afade=t=out:st={max(0,dur-fade)}:d={fade}",
        "-ar", "48000", "-ac", "2", out)


def synthesise(name: str, dur: float, out: str, seed: int = 7):
    """One recipe per asset. Deterministic: same ffmpeg in, same audio out."""
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    if name == "bed_desert_road":
        _noise(dur, out, "pink", lowpass=1800, tremolo=(0.08, 0.5), volume=0.5)
    elif name == "bed_village_night":
        _noise(dur, out, "brown", highpass=300, lowpass=6000, volume=0.35)
    elif name == "bed_sugarcane":
        _noise(dur, out, "brown", highpass=200, lowpass=4000, tremolo=(0.12, 0.6), volume=0.4)
    elif name == "bed_flat_interior":
        _ff("-f", "lavfi", "-i", f"anoisesrc=d={dur}:c=brown:a=0.15",
            "-f", "lavfi", "-i", f"sine=f=50:d={dur}",
            "-filter_complex", "[0]lowpass=f=1200[a];[1]volume=0.05[b];[a][b]amix=inputs=2:duration=first,"
                               f"afade=t=in:d=1,afade=t=out:st={max(0,dur-1)}:d=1",
            "-ar", "48000", "-ac", "2", out)
    elif name == "bed_cemetery":
        _noise(dur, out, "pink", lowpass=900, tremolo=(0.05, 0.4), volume=0.28)
    elif name == "bed_rain_flood":
        _noise(dur, out, "white", highpass=800, lowpass=9000, volume=0.4)
    elif name == "fx_footsteps_wood":
        _ff("-f", "lavfi", "-i", f"anoisesrc=d={dur}:c=pink:a=0.45",
            "-af", "highpass=f=180,lowpass=f=2200,agate=threshold=0.06:ratio=6:attack=4:release=90",
            "-ar", "48000", "-ac", "2", out)
    elif name == "fx_paper_rustle":
        _ff("-f", "lavfi", "-i", f"anoisesrc=d={dur}:c=white:a=0.5",
            "-af", "highpass=f=1800,lowpass=f=9000,tremolo=f=11:d=0.85,volume=0.6,"
                   "afade=t=in:d=0.03,afade=t=out:st=0.9:d=0.4",
            "-ar", "48000", "-ac", "2", out)
    elif name == "fx_footsteps_stone":
        _ff("-f", "lavfi", "-i", f"anoisesrc=d={dur}:c=white:a=0.5",
            "-af", "highpass=f=900,lowpass=f=6000,agate=threshold=0.08:ratio=8:attack=3:release=60",
            "-ar", "48000", "-ac", "2", out)
    elif name == "fx_distant_call":
        _ff("-f", "lavfi", "-i", f"sine=f=320:d={dur}",
            "-af", f"tremolo=f=3:d=0.6,lowpass=f=1400,aecho=0.8:0.7:230:0.45,volume=0.5,"
                   f"afade=t=out:st={max(0,dur-0.6)}:d=0.6",
            "-ar", "48000", "-ac", "2", out)
    elif name == "fx_scream_muffled":
        _ff("-f", "lavfi", "-i", f"sine=f=700:d={dur}",
            "-af", f"vibrato=f=7:d=0.8,lowpass=f=900,highpass=f=120,volume=0.45,"
                   f"afade=t=in:d=0.05,afade=t=out:st={max(0,dur-0.5)}:d=0.5",
            "-ar", "48000", "-ac", "2", out)
    elif name == "bed_market_egypt":
        _noise(dur, out, "pink", highpass=180, lowpass=4200, tremolo=(0.4, 0.45), volume=0.4)
    elif name == "bed_crowd_distant":
        _noise(dur, out, "pink", highpass=300, lowpass=2200, tremolo=(0.18, 0.5), volume=0.26)
    elif name == "bed_market":
        _noise(dur, out, "pink", highpass=250, lowpass=3500, tremolo=(0.3, 0.5), volume=0.35)
    elif name == "fx_door_slam":
        _ff("-f", "lavfi", "-i", f"anoisesrc=d={dur}:c=white:a=0.9",
            "-af", f"lowpass=f=400,afade=t=out:st=0.05:d={max(0.05,dur-0.05)},volume=1.4",
            "-ar", "48000", "-ac", "2", out)
    elif name in ("fx_door_creak", "fx_door_creak_real"):
        _ff("-f", "lavfi", "-i", f"sine=f=180:d={dur}",
            "-af", f"vibrato=f=6:d=0.9,volume=0.35,afade=t=in:d=0.2,afade=t=out:st={max(0,dur-0.4)}:d=0.4",
            "-ar", "48000", "-ac", "2", out)
    elif name == "fx_footsteps_dirt":
        _ff("-f", "lavfi", "-i", f"anoisesrc=d={dur}:c=brown:a=0.6",
            "-af", "highpass=f=120,lowpass=f=2500,agate=threshold=0.05:ratio=6:attack=5:release=80",
            "-ar", "48000", "-ac", "2", out)
    elif name == "fx_heartbeat":
        _ff("-f", "lavfi", "-i", f"sine=f=55:d={dur}",
            "-af", f"tremolo=f=1.2:d=0.95,volume=0.7,afade=t=out:st={max(0,dur-1)}:d=1",
            "-ar", "48000", "-ac", "2", out)
    elif name in ("fx_match", "fx_match_synth"):
        _ff("-f", "lavfi", "-i", f"anoisesrc=d={dur}:c=white:a=0.7",
            "-af", f"highpass=f=2000,afade=t=in:d=0.02,afade=t=out:st={max(0.05,dur-0.3)}:d=0.3,volume=0.8",
            "-ar", "48000", "-ac", "2", out)
    elif name == "fx_wind_gust":
        _noise(dur, out, "pink", lowpass=2500, tremolo=(0.2, 0.7), volume=0.6)
    elif name == "fx_water_drip":
        _ff("-f", "lavfi", "-i", f"sine=f=1200:d={dur}",
            "-af", f"volume=0.5,afade=t=out:st=0.02:d={max(0.02,dur-0.02)}",
            "-ar", "48000", "-ac", "2", out)
    elif name == "fx_tension_drone":
        _ff("-f", "lavfi", "-i", f"sine=f=60:d={dur}",
            "-f", "lavfi", "-i", f"sine=f=90:d={dur}",
            "-filter_complex", "[0]volume=0.25[a];[1]volume=0.12[b];[a][b]amix=inputs=2:duration=first,"
                               f"afade=t=in:d=2,afade=t=out:st={max(0,dur-2)}:d=2",
            "-ar", "48000", "-ac", "2", out)
    elif name == "fx_sub_boom":
        _ff("-f", "lavfi", "-i", f"sine=f=38:d={dur}",
            "-af", f"volume=0.9,afade=t=out:st=0.05:d={max(0.05,dur-0.05)}",
            "-ar", "48000", "-ac", "2", out)
    else:
        _noise(dur, out, "pink", volume=0.3)


# the recipe script is data the package runs, so it ships in the same share directory as the
# manifest and is found the same way. Resolving it from the package directory's grandparents only
# worked in a checkout: in site-packages that path is <prefix>/lib/assets/sfx-build.sh, and
# `masry-voice assets --src ...` died with a CalledProcessError traceback instead of building.
SCRIPT = str(paths.find("assets", "sfx-build.sh") or paths.CHECKOUT / "assets" / "sfx-build.sh")


def build_verified(src_dir: str, out_dir: str = "assets/audio", verbose=True):
    """Run the verified recipe script. Needs the CC0 sources named <freesound-id>.wav in src_dir."""
    os.makedirs(out_dir, exist_ok=True)
    if not os.path.exists(SCRIPT):
        raise SystemExit(f"masry-voice: the verified recipe script is not here: {SCRIPT}\n"
                         f"  it ships with the source tree and the wheel; reinstall the package, "
                         f"or run this from a checkout")
    if verbose:
        print(f"  verified recipes: {SCRIPT}\n  sources: {src_dir}\n  out: {out_dir}")
    try:
        subprocess.run(["bash", SCRIPT, src_dir, out_dir], check=True)
    except subprocess.CalledProcessError as e:
        raise SystemExit(f"masry-voice: the recipe script stopped with exit {e.returncode}; "
                         f"its own message is above")
    return sorted(f for f in os.listdir(out_dir) if f.endswith(".wav"))


def build_all(out_dir: str = "assets/audio", verbose=True, src_dir: str | None = None):
    """With src_dir: run the verified recipes. Without: generate documented stand-ins."""
    if src_dir:
        return build_verified(src_dir, out_dir, verbose=verbose)
    if not os.path.exists(MANIFEST):
        raise SystemExit(f"masry-voice: no asset manifest at {MANIFEST}. It ships with the source "
                         f"tree; reinstall from a checkout, or run this from the repository root.")
    manifest = json.load(open(MANIFEST, encoding="utf-8"))
    os.makedirs(out_dir, exist_ok=True)
    made = []
    for a in manifest["assets"]:
        path = os.path.join(out_dir, a["file"])
        synthesise(a["file"].replace(".wav", ""), float(a["duration_s"]), path)
        made.append(a["file"])
        if verbose:
            print(f"  built (stand-in) {a['file']}")
    return made


if __name__ == "__main__":
    build_all()
