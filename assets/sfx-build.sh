#!/usr/bin/env bash
# بعد نص الليل — sound library build script
# Rebuilds every asset in the library. Nothing here is hand-edited audio.
#
# Requires: ffmpeg (with libmp3lame), python3, ffprobe, numpy (one effect is generated in numpy).
# Usage:  ./sfx-build.sh <SRC_DIR> <OUT_DIR>
#   SRC_DIR holds the CC0 source files listed in assets/manifest.json, named <freesound-id>.wav
#   (48 kHz stereo). Everything else is generated from noise and sine sources.
#
set -euo pipefail
SRC=${1:-src}; OUT=${2:-lib}

# fail with a sentence, not a wall of ffmpeg errors, when the sources are not there
if [ ! -f "$SRC/400353.wav" ]; then
  echo "sfx-build: $SRC does not look like the CC0 source directory." >&2
  echo "  It needs the files listed in assets/manifest.json, named <freesound-id>.wav" >&2
  echo "  (48 kHz stereo). docs/assets.md says where each id comes from." >&2
  exit 2
fi

mkdir -p "$OUT"

# ---------- 1. beds (60 s, -28 LUFS) -----------------------------------------
# village night: crickets + low wind, 2.4 kHz cricket peak cut so it clears consonants
ffmpeg -y -v error -ss 20 -t 60 -i "$SRC/400353.wav" -ss 0 -t 60 -i "$SRC/881374.wav" -filter_complex "\
[0:a]equalizer=f=2380:width_type=q:w=2.5:g=-7,highpass=f=90,lowpass=f=10000[c];\
[1:a]highpass=f=90,lowpass=f=900,volume=0.30,apad=whole_dur=60[w];\
[c][w]amix=inputs=2:duration=first:normalize=0,afade=t=in:st=0:d=2.5,afade=t=out:st=57:d=3,volume=2.0[o]" \
  -map "[o]" "$OUT/bed_village_night.wav"

# sugarcane / dry corn field + distant crickets
ffmpeg -y -v error -ss 4 -t 60 -i "$SRC/454368.wav" -ss 40 -t 60 -i "$SRC/400353.wav" -filter_complex "\
[0:a]highpass=f=80,lowpass=f=11000[c];\
[1:a]highpass=f=2200,volume=0.10,apad=whole_dur=60[w];\
[c][w]amix=inputs=2:duration=first:normalize=0,afade=t=in:st=0:d=2.5,afade=t=out:st=57:d=3,volume=2.2[o]" \
  -map "[o]" "$OUT/bed_sugarcane.wav"

# desert road: pure synthesis
ffmpeg -y -v error -f lavfi -i "anoisesrc=d=60:c=pink:a=0.7" -f lavfi -i "anoisesrc=d=60:c=brown:a=0.5" -filter_complex "\
[0:a]highpass=f=180,lowpass=f=1400,tremolo=f=0.12:d=0.5,volume=0.55[p];\
[1:a]lowpass=f=220,volume=0.8[b];\
[p][b]amix=inputs=2:normalize=0,aformat=channel_layouts=stereo,aecho=0.7:0.5:180:0.3,afade=t=in:st=0:d=3,afade=t=out:st=56:d=4,volume=2.2[o]" \
  -map "[o]" -t 60 "$OUT/bed_desert_road.wav"

# old flat interior: room tone + 50 Hz hum + muffled street (hum and street synthesised)
ffmpeg -y -v error -ss 20 -t 60 -i "$SRC/635732.wav" -f lavfi -i "sine=f=50:d=60" -f lavfi -i "anoisesrc=d=60:c=pink:a=0.3" -filter_complex "\
[0:a]highpass=f=60,lowpass=f=8000[c];[1:a]volume=0.06[h];[2:a]lowpass=f=500,volume=0.10[s];\
[c][h][s]amix=inputs=3:normalize=0,afade=t=in:st=0:d=2.5,afade=t=out:st=57:d=3,volume=2.4[o]" \
  -map "[o]" -t 60 "$OUT/bed_flat_interior.wav"

# cemetery: quiet forest night + wind
ffmpeg -y -v error -ss 15 -t 60 -i "$SRC/776080.wav" -ss 60 -t 60 -i "$SRC/881374.wav" -filter_complex "\
[0:a]highpass=f=70,lowpass=f=9000[c];[1:a]highpass=f=100,lowpass=f=700,volume=0.45,apad=whole_dur=60[w];\
[c][w]amix=inputs=2:duration=first:normalize=0,afade=t=in:st=0:d=3,afade=t=out:st=56:d=4,volume=3.0[o]" \
  -map "[o]" "$OUT/bed_cemetery.wav"

# rain / flood: rain + synthesised rumble
ffmpeg -y -v error -ss 30 -t 60 -i "$SRC/666624.wav" -f lavfi -i "anoisesrc=d=60:c=brown:a=0.6" -filter_complex "\
[0:a]highpass=f=120,lowpass=f=9000[c];[1:a]lowpass=f=180,volume=0.7[b];\
[c][b]amix=inputs=2:normalize=0,afade=t=in:st=0:d=2.5,afade=t=out:st=57:d=3,volume=1.5[o]" \
  -map "[o]" -t 60 "$OUT/bed_rain_flood.wav"

# Egyptian souq: Khan el-Khalili bazaar + Attaba street vendors
ffmpeg -y -v error -ss 30 -t 60 -i "$SRC/511005.wav" -ss 8 -t 60 -i "$SRC/683118.wav" -filter_complex "\
[0:a]highpass=f=110,lowpass=f=5500[c];[1:a]highpass=f=150,lowpass=f=5000,volume=0.55,apad=whole_dur=60[w];\
[c][w]amix=inputs=2:duration=first:normalize=0,afade=t=in:st=0:d=2.5,afade=t=out:st=57:d=3[o]" \
  -map "[o]" "$OUT/bed_market_egypt.wav"

# generic street walla (Arabic quarter + French market)
ffmpeg -y -v error -ss 10 -t 60 -i "$SRC/239920.wav" -ss 6 -t 60 -i "$SRC/704777.wav" -filter_complex "\
[0:a]highpass=f=100,lowpass=f=6000[c];[1:a]highpass=f=150,lowpass=f=5000,volume=0.45,apad=whole_dur=60[w];\
[c][w]amix=inputs=2:duration=first:normalize=0,afade=t=in:st=0:d=2.5,afade=t=out:st=57:d=3,volume=2.0[o]" \
  -map "[o]" "$OUT/bed_market.wav"

# distant crowd heard from far away
ffmpeg -y -v error -ss 40 -t 60 -i "$SRC/868858.wav" -af "highpass=f=120,lowpass=f=4200,afade=t=in:st=0:d=3,afade=t=out:st=56:d=4" \
  "$OUT/bed_crowd_distant.wav"

# ---------- 2. effects -------------------------------------------------------
# wooden door slam: crack + 58 Hz thump + room tail
ffmpeg -y -v error -f lavfi -i "anoisesrc=d=0.30:c=brown:a=1" -f lavfi -i "sine=f=58:d=0.55" -f lavfi -i "anoisesrc=d=0.05:c=white:a=0.9" -filter_complex "\
[0:a]afade=t=out:st=0.01:d=0.28,lowpass=f=2200[n];[1:a]afade=t=out:st=0.03:d=0.5,volume=1.4[t];\
[2:a]afade=t=out:st=0.005:d=0.045,highpass=f=900,volume=0.7[k];\
[n][t][k]amix=inputs=3:normalize=0,aecho=0.8:0.55:55|130|240:0.35|0.18|0.08,aformat=channel_layouts=stereo[o]" \
  -map "[o]" "$OUT/fx_door_slam.wav"

# synthetic door creak (fallback for fx_door_creak_real)
ffmpeg -y -v error -f lavfi -i "anoisesrc=d=1.6:c=white:a=0.5" -af "\
bandpass=f=1100:width_type=q:w=6,tremolo=f=9:d=0.8,volume=2.5,highpass=f=400,lowpass=f=2600,afade=t=in:st=0:d=0.15,afade=t=out:st=1.2:d=0.4,aecho=0.7:0.4:90:0.25,aformat=channel_layouts=stereo" \
  "$OUT/fx_door_creak.wav"

# footsteps on packed dirt (5 steps, soft transients)
ffmpeg -y -v error -f lavfi -i "anoisesrc=d=3.2:c=pink:a=0.9" -af "\
lowpass=f=1600,highpass=f=90,volume='if(lt(mod(t,0.64),0.11), exp(-mod(t,0.64)*26), 0)':eval=frame,volume=2.0,aecho=0.6:0.3:70:0.2,aformat=channel_layouts=stereo,afade=t=out:st=3.0:d=0.2" \
  -t 3.2 "$OUT/fx_footsteps_dirt.wav"

# footsteps on stone / tile (5 steps, harder transient + tight slap)
ffmpeg -y -v error -f lavfi -i "anoisesrc=d=3.2:c=white:a=0.8" -f lavfi -i "anoisesrc=d=3.2:c=brown:a=0.6" -filter_complex "\
[0:a]volume='if(lt(mod(t,0.60),0.035), exp(-mod(t,0.60)*70), 0)':eval=frame,bandpass=f=2600:width_type=q:w=1.2,volume=1.6[h];\
[1:a]volume='if(lt(mod(t,0.60),0.09), exp(-mod(t,0.60)*30), 0)':eval=frame,lowpass=f=900,volume=1.1[l];\
[h][l]amix=inputs=2:normalize=0,aecho=0.55:0.25:35|70:0.35|0.15,aformat=channel_layouts=stereo,afade=t=out:st=3.0:d=0.2[o]" \
  -map "[o]" -t 3.2 "$OUT/fx_footsteps_stone.wav"

# footsteps on wood (floorboard): hard click + low thump + short creak tail
ffmpeg -y -v error -f lavfi -i "anoisesrc=d=3.2:c=white:a=0.8" -f lavfi -i "anoisesrc=d=3.2:c=brown:a=0.9" -f lavfi -i "anoisesrc=d=3.2:c=pink:a=0.5" -filter_complex "\
[0:a]volume='if(lt(mod(t,0.62),0.045), exp(-mod(t,0.62)*60), 0)':eval=frame,bandpass=f=1800:width_type=q:w=1.0,volume=1.3[k];\
[1:a]volume='if(lt(mod(t,0.62),0.14), exp(-mod(t,0.62)*24), 0)':eval=frame,lowpass=f=600,volume=1.5[th];\
[2:a]volume='if(lt(mod(t,0.62),0.22), 0.25*exp(-mod(t,0.62)*9), 0)':eval=frame,bandpass=f=950:width_type=q:w=5,tremolo=f=13:d=0.6,volume=1.0[cr];\
[k][th][cr]amix=inputs=3:normalize=0,aecho=0.5:0.25:45|95:0.3|0.12,aformat=channel_layouts=stereo,afade=t=out:st=3.0:d=0.2[o]" \
  -map "[o]" -t 3.2 "$OUT/fx_footsteps_wood.wav"

# heartbeat (real recording, trimmed and low-passed)
ffmpeg -y -v error -ss 2 -t 16 -i "$SRC/332821.wav" -af "highpass=f=30,lowpass=f=400,aformat=channel_layouts=stereo" "$OUT/fx_heartbeat.wav"

# match strike (real)
ffmpeg -y -v error -t 3.0 -i "$SRC/172146.wav" -af "highpass=f=300,lowpass=f=12000,afade=t=out:st=2.0:d=1.0,aformat=channel_layouts=stereo" "$OUT/fx_match.wav"

# match strike (synthesised): crack + fizz
ffmpeg -y -v error -f lavfi -i "anoisesrc=d=1.4:c=white:a=0.9" -f lavfi -i "anoisesrc=d=1.4:c=pink:a=0.5" -filter_complex "\
[0:a]volume='if(lt(t,0.035), exp(-t*120), 0)':eval=frame,highpass=f=1200[k];\
[1:a]bandpass=f=2400:width_type=q:w=3,volume='if(gt(t,0.03), 0.35*exp(-(t-0.03)*4.5), 0)':eval=frame[f];\
[k][f]amix=inputs=2:normalize=0,aecho=0.6:0.3:80:0.15,aformat=channel_layouts=stereo[o]" \
  -map "[o]" "$OUT/fx_match_synth.wav"

# wind gust: 4 s swell
ffmpeg -y -v error -f lavfi -i "anoisesrc=d=8:c=pink:a=0.8" -f lavfi -i "anoisesrc=d=8:c=brown:a=0.6" -filter_complex "\
[0:a]highpass=f=120,lowpass=f=1600,volume='0.15+0.85*exp(-pow((t-4.0)/2.2,2))':eval=frame,volume=2.0[p];\
[1:a]lowpass=f=300,volume='0.1+0.9*exp(-pow((t-4.0)/2.6,2))':eval=frame,volume=1.6[b];\
[p][b]amix=inputs=2:normalize=0,aecho=0.7:0.4:140:0.2,aformat=channel_layouts=stereo[o]" \
  -map "[o]" "$OUT/fx_wind_gust.wav"

# water drip
ffmpeg -y -v error -f lavfi -i "sine=f=900:d=0.12" -af "\
volume=0.6,afade=t=out:st=0.02:d=0.10,aecho=0.8:0.6:120|260|420:0.4|0.2|0.1,aformat=channel_layouts=stereo" \
  -t 1.5 "$OUT/fx_water_drip.wav"

# tension drone: 48 Hz + 72.5 Hz + noise, slow tremolo
ffmpeg -y -v error -f lavfi -i "sine=f=48:d=30" -f lavfi -i "sine=f=72.5:d=30" -f lavfi -i "anoisesrc=d=30:c=brown:a=0.4" -filter_complex "\
[0:a]volume=0.5[a];[1:a]volume=0.25[b];[2:a]lowpass=f=140,volume=0.35[c];\
[a][b][c]amix=inputs=3:normalize=0,tremolo=f=0.1:d=0.4,aformat=channel_layouts=stereo,afade=t=in:st=0:d=4,afade=t=out:st=26:d=4,volume=1.2[o]" \
  -map "[o]" -t 30 "$OUT/fx_tension_drone.wav"

# sub boom
ffmpeg -y -v error -f lavfi -i "sine=f=42:d=1.4" -f lavfi -i "anoisesrc=d=1.4:c=brown:a=0.7" -filter_complex "\
[0:a]afade=t=out:st=0.05:d=1.3,volume=1.5[t];[1:a]lowpass=f=300,afade=t=out:st=0.05:d=1.2,volume=0.9[n];\
[t][n]amix=inputs=2:normalize=0,aformat=channel_layouts=stereo[o]" -map "[o]" "$OUT/fx_sub_boom.wav"

# paper / envelope rustle (numpy): rip, then separated crinkles
python3 - "$OUT/fx_paper_rustle.wav" <<'PYGEN'
import sys, wave, numpy as np
sr=48000; dur=1.3; n=int(sr*dur); rng=np.random.default_rng(11); t=np.arange(n)/sr
def band(x,lo,hi,soft=400):
    X=np.fft.rfft(x); f=np.fft.rfftfreq(len(x),1/sr)
    m=((f>lo)&(f<hi)).astype(float); m*=np.clip((f-lo)/soft,0,1)*np.clip((hi-f)/soft,0,1)
    return np.fft.irfft(X*m,n=len(x))
rip=band(rng.normal(0,1,n),900,11000)
renv=np.clip((0.30-t)/0.30,0,1)**0.7*np.clip(t/0.015,0,1)
renv*=(0.55+0.45*np.sin(2*np.pi*rng.uniform(30,60)*t)**2)
cr=band(rng.normal(0,1,n),1500,9000); env=np.zeros(n)
for c,w,a in [(0.36,0.018,0.9),(0.44,0.012,0.5),(0.53,0.022,0.8),(0.63,0.014,0.45),(0.72,0.026,0.75),(0.84,0.016,0.5),(0.95,0.030,0.65),(1.08,0.020,0.4),(1.19,0.014,0.3)]:
    env+=a*np.exp(-0.5*((t-c)/w)**2)
env/=env.max()
body=band(rng.normal(0,1,n),250,1400)*np.exp(-0.5*((t-0.55)/0.35)**2)
sig=1.0*(rip*renv)+0.8*(cr*env)+0.45*(body/np.abs(body).max())
sig*=np.clip((dur-t)/0.12,0,1); sig/=np.abs(sig).max(); sig*=0.85
st=np.stack([sig,np.roll(sig,int(0.003*sr))*0.96],1)
with wave.open(sys.argv[1],"wb") as w:
    w.setnchannels(2); w.setsampwidth(2); w.setframerate(sr); w.writeframes((st*32767).astype(np.int16).tobytes())
PYGEN

# ---------- 3. sampled one-shots from the manifest sources -------------------
# real wooden door creak: keep the creak itself
ffmpeg -y -v error -ss 0.9 -t 3.8 -i "$SRC/273466.wav" -af "\
highpass=f=90,lowpass=f=7000,afade=t=in:st=0:d=0.12,afade=t=out:st=3.5:d=0.3" "$OUT/fx_door_creak_real.wav"

# distant human call: a shout pushed far away (low-pass, long tail, quiet)
ffmpeg -y -v error -i "$SRC/737957.wav" -af "\
highpass=f=200,lowpass=f=1400,aecho=0.8:0.7:230|470|760:0.45|0.3|0.18,volume=1.0,afade=t=in:st=0:d=0.05,afade=t=out:st=1.9:d=0.6,aformat=channel_layouts=stereo" \
  "$OUT/fx_distant_call.wav"

# muffled scream heard through a wall
ffmpeg -y -v error -i "$SRC/844113.wav" -af "\
lowpass=f=900,highpass=f=120,aecho=0.6:0.4:90|190:0.3|0.15,aformat=channel_layouts=stereo" "$OUT/fx_scream_muffled.wav"

# ---------- 4. loudness match ------------------------------------------------
python3 - "$OUT" <<'PY'
import subprocess,re,sys,os
out=sys.argv[1]
T={"bed_":-28,"fx_door_slam":-16,"fx_sub_boom":-16,"fx_distant_call":-27,"fx_scream_muffled":-22,
   "fx_wind_gust":-26,"fx_door_creak_real":-26,"fx_door_creak":-28,"fx_footsteps_dirt":-26,
   "fx_footsteps_stone":-24,"fx_footsteps_wood":-24,"fx_paper_rustle":-26,"fx_water_drip":-30,"fx_heartbeat":-24,"fx_tension_drone":-30,
   "fx_match":-18,"fx_match_synth":-18}
def lufs(f):
    p=subprocess.run(["ffmpeg","-nostats","-v","info","-i",f,"-af","ebur128","-f","null","-"],capture_output=True,text=True).stderr
    m=re.findall(r"I:\s+(-?[\d.]+) LUFS",p); return float(m[-1]) if m else None
for fn in sorted(os.listdir(out)):
    if not fn.endswith(".wav"): continue
    tgt=next((v for k,v in T.items() if fn.startswith(k)),None)
    if tgt is None: continue
    f=os.path.join(out,fn); cur=lufs(f)
    if cur is None or cur<=-69: print("SKIP silent",fn); continue
    g=max(-24,min(36,tgt-cur))
    subprocess.run(["ffmpeg","-y","-v","error","-i",f,"-af",f"volume={g:.1f}dB,alimiter=limit=0.95","-ar","48000",f+".n.wav"],check=True)
    os.replace(f+".n.wav",f)
    print(f"{fn:26s} {cur:7.1f} -> {lufs(f):7.1f} LUFS")
PY
echo "build complete: $(ls "$OUT"/*.wav | wc -l) files in $OUT"
