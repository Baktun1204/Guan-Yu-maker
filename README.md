# Guan Yu Maker

Upload a picture of a person or character and they come out as Guan Yu: the
main colour of their clothes turns green and a long beard is added to the
face. Works on photographs and on drawn characters (anime, cartoon, chibi,
sketches, 3D renders), with one person or several.

It is a static site with no build step and no server. Everything runs in
the visitor's browser, so nothing is uploaded.

## How it works

Every face is first classified as a photograph or a drawing, then handled
by the matching pipeline.

**Photographs** (`app.js`)
- MediaPipe face mesh for the face; a face-box detector and a pose model
  catch side-on and small faces the mesh misses, and the picture is also
  searched in tiles so faces in wide group shots are found.
- MediaPipe multiclass segmentation for clothes and hair, run per person
  when there are several.
- The beard (`beard.js`) is thousands of individually shaded hairs gathered
  into wavy locks, tinted from the person's own hair, lit from the side the
  face is lit from, and hung under gravity from the jaw. Side-on heads get a
  beard that starts under the visible ear.

**Drawings** (`anime.js`)
- An anime face detector, then a landmark model run three ways (as is,
  mirrored, zoomed out) whose points only count when the runs agree. Colour
  analysis and the photo mesh fill in where the landmark model is unsure.
- Skin, hair and outline colours are read from the drawing, so the beard is
  inked with the drawing's own line weight (or none, for line-less art) and
  follows the real jaw line.
- Clothes are whatever belongs to the cut-out character that is not skin,
  hair or face.

**Clothes** (`colour.js`): each person's dominant clothing colour is found
by clustering and only that colour is turned green, keeping the shading.

## Run locally

```
python3 -m http.server 8000
```

Then open http://localhost:8000. Add `?debug` to the URL to draw the
detected face geometry instead of the beard.

## Put it online

Any static host works. On GitHub: Settings → Pages → Deploy from a branch,
pick the branch and the `/ (root)` folder.

The first visit downloads about 75 MB of models (cached afterwards). The
libraries and the photo models come from public CDNs; the drawing models are
in `models/` (see `models/README.md` for sources and licences).

## Known limits

- Drawn faces seen from the side, or two faces overlapping, are placed only
  roughly.
- A long beard is drawn over whatever is in front of the chest (hands,
  objects).
- On drawings with see-through or heavily patterned clothes the recolouring
  can be partial.
