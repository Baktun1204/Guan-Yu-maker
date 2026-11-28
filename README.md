# Guan Yu Maker

Upload a picture of a person and they come out as Guan Yu: the main colour of
their clothes turns green and a long black beard is added to the face.

It is a static site (`index.html`, `style.css`, `app.js`) with no build step
and no server. Images are processed in the browser with MediaPipe
(clothes segmentation and face landmarks), so nothing is uploaded.

## Run locally

```
python3 -m http.server 8000
```

Then open http://localhost:8000.

## Put it online

Any static host works. On GitHub: Settings → Pages → Deploy from a branch,
pick the branch and the `/ (root)` folder.

## Known limits

The detection models are trained on photos. Real people work well; drawn or
anime characters are often only partly detected (patchy clothes, no beard).
