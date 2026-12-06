# Getting suitable footage

**Do not download broadcast matches without permission.** Use footage you own or that is explicitly licensed for reuse.

## What works best

* A **wide, elevated "tactical" camera** showing most of the pitch (Veo/Pixellot-style, drone, stand-mounted, or a coach's tripod at the halfway line); fixed or slowly panning.
* ≥ 1080p, 25–30 fps, 30–120 s clips of continuous play (no cuts, no replays) – start with short clips; on CPU use *stride 2–4*.
* Training-ground footage of small-sided games works well (set recording type *training*, camera *fixed*).

Close-ups, celebrations, cut-heavy highlights and very low resolution (< 480p) mainly show the pipeline running; they rarely yield off-ball insights – that is expected and correct.

## Legitimate sources

* Your own club/academy recordings (ask players/guardians for consent where required).
* Wikimedia Commons (search "association football" video; check each file's licence, CC0 / CC BY need no permission beyond attribution).
* Pexels / Pixabay stock videos (free licence; mostly short, non-tactical views).
* Academic datasets with research licences (e.g. SoccerNet – requires signing their NDA/terms; do not redistribute).

Convert unsupported containers (e.g. `.webm`) to MP4 with the bundled ffmpeg:

```powershell
python -c "import imageio_ffmpeg;print(imageio_ffmpeg.get_ffmpeg_exe())"   # path of the ffmpeg binary
<that path> -i clip.webm -c:v libx264 -pix_fmt yuv420p clip.mp4
```

## No footage at all?

Use the sidebar **Load synthetic demo** (or `python -m offball.cli demo`). It is a rule-based simulation, labelled SYNTHETIC in the app, video and report, intended only to demonstrate the visualisations.

## Calibration tips

Pick four clearly visible landmarks that are not collinear (pitch corners, penalty-box corners, centre-circle/halfway-line intersections), read their pixel coordinates from the first analysed frame (the setup page overlays your points), and select the same landmarks in the dropdowns.
