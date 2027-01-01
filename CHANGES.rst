..
  This file is updated by setup.py. Do not edit.

Revisions
=========

2027.1.1

- Improve type annotations and documentation.

2026.11.6

- Fix undefined enum values overwriting UNKNOWN member value (breaking).
- Fix autoname to use center of bounding box (breaking).
- Fix writing names, properties, and text with non-BMP characters.
- Fix unwrapping of empty bounding boxes.
- Fix coordinates of subpixel RECT and OVAL ROIs.
- Fix various edge cases in reading, writing, and hexcolor.
- Raise ValueError on oversized data and skip non-ROI ZIP entries (breaking).
- Add text_draw_string_mode field.
- Improve plotting (closed and filled shapes, colors, pixel offset).

2026.9.22

- Accept buffer objects and avoid unnecessary copies in ImagejRoi.frombytes.

2026.7.30

- Use Java compatible rounding for subpixel coordinates (breaking).
- Recover roi names stored as Latin-1 instead of UTF-16.
- Drop support for Python 3.11 and numpy 2.0 (SPEC0).
- Support Python 3.15.

2026.2.10

- Revise wrapping of integer coordinates again (breaking).
- Bump file version to 229.
- Support groups > 255 (untested).
- Support IMAGE subtype (requires imagecodecs).
- Add point_type and point_size properties for point ROIs.
- Do not return empty paths in path2coords.
- Improve documentation.

2026.1.29

- Fix code review issues.

2026.1.22

- Fix boolean codec in ImagejRoi.properties.

2026.1.20

- Fix reading ImagejRoi.props.
- Add ImagejRoi.properties property to decode and encode ImagejRoi.props.

2026.1.8

- Improve code quality.
- Drop support for Python 3.10.

2025.12.12

- Move tests to separate module.

2025.5.10

- Support Python 3.14.

2025.2.20

- Drop support for Python 3.9.

2024.9.15

- Improve typing.
- Deprecate Python 3.9, support Python 3.13.

2024.5.24

- Fix docstring examples not correctly rendered on GitHub.

2024.3.20

- Fix writing generator of ROIs (#9).

2024.1.10

- Support text rotation.
- Improve text rendering.
- Avoid array copies.
- Limit size read from files.

2023.8.30

- Fix linting issues.
- Add py.typed marker.

2023.5.12

- Improve object repr and type hints.
- Drop support for Python 3.8 and numpy < 1.21 (NEP29).

2023.2.12

- Delay import of zipfile.
- Verify shape of coordinates on write.

2022.9.19

- Fix integer coordinates to -5000..60536 conforming with ImageJ (breaking).
- Add subpixel_coordinates in frompoints for out-of-range integer coordinates.

2022.7.29

- Update metadata.

2022.3.18

- Fix creating ROIs from float coordinates exceeding int16 range (#7).
- Fix bottom-right bounds in ImagejRoi.frompoints.

2022.2.2

- Add type hints.
- Change ImagejRoi to dataclass.
- Drop support for Python 3.7 and numpy < 1.19 (NEP29).

2021.6.6

- Add enums for point types and sizes.

2020.11.28

- Support group attribute.
- Add roiread and roiwrite functions (#3).
- Use UUID as default name of ROI in ImagejRoi.frompoints (#2).

2020.8.13

- Support writing to ZIP file.
- Support os.PathLike file names.

2020.5.28

- Fix int32 to hex color conversion.
- Fix coordinates of closing path.
- Fix reading TIFF files with no overlays.

2020.5.1

- Split positions from counters.

2020.2.12

- Initial release.
