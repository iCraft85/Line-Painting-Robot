# AprilTags

Family `tag36h11`, IDs 0 to 15. Source images from [AprilRobotics/apriltag-imgs](https://github.com/AprilRobotics/apriltag-imgs).

| File | Use |
|---|---|
| `tag36h11_00-15_8in.pdf` | Print. One tag per letter page. 8.0 in overall, black square 6.4 in (162.6 mm). |
| `svg/` | Vector tags, same size. For resizing or laser cutting. |
| `png/` | Official 10x10 px source images (1 px per cell). |

## Printing
1. Print the PDF at 100% / Actual size. Do not use "Fit to page".
2. Measure the black square edge. Use the measured value as `tag_size` in `config/tags.yaml`.
3. Mount flat on a rigid backing. Keep the white border intact.

## Other sizes
The SVG width includes the 1-cell white border: SVG width = black square x 10 / 8. Scale the SVG to match, or regenerate from `png/` with `tag_to_svg.py` in the source repo.
