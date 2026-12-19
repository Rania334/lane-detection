# Lane detection

Finds the two lane lines in road video with classical computer vision, and measures how far the car is from
the centre of the lane. No training and no GPU needed.

![Demo: detected lane and offset from the centre](docs/demo.gif)

## How it works

1. Greyscale and Gaussian blur, then **Canny** edges
2. Keep only the road area with a region-of-interest mask
3. **Probabilistic Hough transform** to find line segments
4. Drop segments that are too flat or too steep, then split the rest into left and right
5. Average each side into one line, with longer segments counting more
6. Smooth over time, and remember a lost line for a few frames
7. **Offset** = camera centre minus lane centre, in pixels and as a share of the lane width. A steering
   controller can use it as its error signal.

## Run it

```
pip install -r requirements.txt
python -m lane_detection --input road.mp4 --output lanes.mp4 --csv offset.csv
python -m lane_detection --input 0 --show
```

## Results

| Video | Frames | Both lines reported |
|---|---|---|
| solidWhiteRight | 221 | 221 |
| solidYellowLeft | 681 | 681 |
| challenge (shadows, curve, pale road) | 251 | 251 |

A line counts as reported if it was detected or remembered from the last 8 frames. This measures stability,
not accuracy: the videos have no labelled lanes to compare with.

## Limits

- Lanes are modelled as straight lines, so sharp curves are only approximated.
- The road area is fixed. A camera at a different height or angle needs new `roi` values in `Settings`.

## Credits

Based on [simple-lane-detection](https://github.com/kemfic/simple-lane-detection) by Kemal Ficici (MIT licence).
I added the lane-centre offset, resolution-independent settings, slope filtering, weighted averaging, temporal
smoothing, camera input, CSV output and tests. The test videos come from Udacity's
[CarND-LaneLines-P1](https://github.com/udacity/CarND-LaneLines-P1).

---

More of my work: [rania334.github.io/portfolio](https://rania334.github.io/portfolio/)
