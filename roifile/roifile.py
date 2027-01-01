# roifile.py

# Copyright (c) 2020-2027, Christoph Gohlke
# All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice,
#    this list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice,
#    this list of conditions and the following disclaimer in the documentation
#    and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its
#    contributors may be used to endorse or promote products derived from
#    this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
# ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
# LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
# CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
# SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
# INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
# CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
# ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
# POSSIBILITY OF SUCH DAMAGE.

# Any code or documentation derived from this source or its documentation,
# including ports, translations, and reimplementations, whether produced by
# humans or AI, MUST retain the above copyright notice and the license text.

"""Read and write ImageJ ROI format.

Roifile is a Python library to read, write, create, and plot `ImageJ`_ ROIs,
an undocumented and ImageJ-specific format to store regions of
interest, geometric shapes, paths, text, and whatnot for image overlays.

.. _ImageJ: https://imagej.net

:Author: `Christoph Gohlke <https://www.cgohlke.com>`_
:License: BSD-3-Clause
:Version: 2027.1.1
:DOI: `10.5281/zenodo.6941603 <https://doi.org/10.5281/zenodo.6941603>`_

Quickstart
----------

Install the roifile package and all dependencies from the
`Python Package Index <https://pypi.org/project/roifile/>`_::

    python -m pip install -U "roifile[all]"

See `Examples`_ and `Documentation <https://www.cgohlke.com/docs/roifile/>`_
for using the programming interface.

Source code, examples, and support are available on
`GitHub <https://github.com/cgohlke/roifile>`_.

Requirements
------------

This revision was tested with the following requirements and dependencies
(other versions may work):

- `CPython <https://www.python.org>`_ 3.12.10, 3.13.17, 3.14.11, 3.15.3 64-bit
- `Numpy <https://pypi.org/project/numpy>`_ 2.6.0
- `Tifffile <https://pypi.org/project/tifffile/>`_ 2027.1.1 (optional)
- `Imagecodecs <https://pypi.org/project/imagecodecs/>`_ 2027.1.1 (optional)
- `Matplotlib <https://pypi.org/project/matplotlib/>`_ 3.11.2 (optional)

Revisions
---------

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

- …

Refer to the CHANGES file for older revisions.

Notes
-----

The ImageJ ROI format cannot store integer coordinate values outside the
range of -5000..60535.

Refer to the ImageJ `RoiDecoder.java
<https://github.com/imagej/ImageJ/blob/master/ij/io/RoiDecoder.java>`_
source code for a reference implementation.

Other Python packages handling ImageJ ROIs:

- `ijpython_roi <https://github.com/dwaithe/ijpython_roi>`_
- `read-roi <https://github.com/hadim/read-roi/>`_
- `sdt-python <https://github.com/schuetzgroup/sdt-python>`_
- `napari_jroitools <https://github.com/jayunruh/napari_jroitools>`_

Examples
--------

Import functions and classes used in these examples:

>>> from roifile import (
...     ImagejRoi,
...     roiread,
...     roiwrite,
...     ROI_TYPE,
...     ROI_POINT_SIZE,
...     ROI_OPTIONS,
... )

Create a new ImagejRoi instance from an array of x, y coordinates,
then set ROI properties:

>>> roi = ImagejRoi.frompoints([[1.1, 2.2], [3.3, 4.4], [5.5, 6.6]])
>>> roi.roitype = ROI_TYPE.POINT
>>> roi.point_size = ROI_POINT_SIZE.LARGE
>>> roi.options |= ROI_OPTIONS.SHOW_LABELS

Export the instance to an ImageJ ROI formatted byte string or file:

>>> out = roi.tobytes()
>>> out[:4]
b'Iout'
>>> roi.tofile('_test.roi')

Read the ImageJ ROI from the file and verify the content:

>>> roi2 = ImagejRoi.fromfile('_test.roi')
>>> roi2 == roi
True
>>> roi.roitype == ROI_TYPE.POINT
True
>>> roi.subpixelresolution
True
>>> roi.coordinates()
array([[1.1, 2.2],
       [3.3, 4.4],
       [5.5, 6.6]], dtype=float32)
>>> roi.left, roi.top, roi.right, roi.bottom
(1, 2, 7, 8)
>>> roi2.name = 'test'

Plot the ROI using matplotlib:

>>> roi.plot()

Write the ROIs to a ZIP file:

>>> roiwrite('_test.zip', [roi, roi2], mode='w')

Read the ROIs from the ZIP file:

>>> rois = roiread('_test.zip')
>>> assert len(rois) == 2 and rois[0] == roi and rois[1].name == 'test'

Write the ROIs to an ImageJ-formatted TIFF file:

>>> import numpy
>>> import tifffile
>>> tifffile.imwrite(
...     '_test.tif',
...     numpy.zeros((9, 9), 'u1'),
...     imagej=True,
...     metadata={'Overlays': [roi.tobytes(), roi2.tobytes()]},
... )

Read the ROIs embedded in an ImageJ-formatted TIFF file:

>>> rois = roiread('_test.tif')
>>> assert len(rois) == 2 and rois[0] == roi and rois[1].name == 'test'

View the overlays stored in an ROI, ZIP, or TIFF file from the command line::

    python -m roifile _test.roi

For an advanced example, see ``roifile_demo.py`` in the source distribution.

"""

from __future__ import annotations

__version__ = '2027.1.1'

__all__ = [
    'ROI_COLOR_NONE',
    'ROI_OPTIONS',
    'ROI_POINT_SIZE',
    'ROI_POINT_TYPE',
    'ROI_SUBTYPE',
    'ROI_TYPE',
    'ImagejRoi',
    '__version__',
    'logger',
    'roiread',
    'roiwrite',
]

import contextlib
import enum
import logging
import os
import struct
import sys
import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Self, override

import numpy

if TYPE_CHECKING:
    from collections.abc import Buffer, Iterable
    from typing import Any, Literal

    from matplotlib.axes import Axes
    from numpy.typing import ArrayLike, NDArray


def roiread(
    filename: os.PathLike[Any] | str,
    /,
    *,
    min_int_coord: int | None = None,
    maxsize: int = 268435456,  # 256 MB
) -> ImagejRoi | list[ImagejRoi]:
    """Return ImagejRoi instance(s) from ROI, ZIP, or TIFF file.

    For ZIP or TIFF files, return a list of ImagejRoi.

    Parameters:
        filename:
            Path to ROI, ZIP, or TIFF file.
        min_int_coord:
            Minimum integer coordinate value for unwrapping.
            Defaults to ``-5000`` (ImageJ standard).
        maxsize:
            Maximum size in bytes of file or ZIP entry.

    Returns:
        Single ROI for ``.roi`` files,
        or list of ROIs for ``.zip`` and ``.tif`` files.

    Raises:
        ValueError:
            File or ZIP entry is larger than ``maxsize``,
            or data is not valid ImageJ ROI data.

    """
    return ImagejRoi.fromfile(
        filename, min_int_coord=min_int_coord, maxsize=maxsize
    )


def roiwrite(
    filename: os.PathLike[Any] | str,
    roi: ImagejRoi | Iterable[ImagejRoi],
    /,
    *,
    name: str | Iterable[str] | None = None,
    mode: Literal['w', 'x', 'a'] | None = None,
) -> None:
    """Write ImagejRoi instance(s) to ROI or ZIP file.

    Write one :py:class:`ImagejRoi` to an ROI file or several to a ZIP file.
    Existing ZIP files are opened for append by default.

    Parameters:
        filename:
            Path to output ``.roi`` or ``.zip`` file.
        roi:
            ROI or ROIs to write.
        name:
            Names of ROIs in ZIP file.
        mode:
            File mode ``'w'`` (write), ``'x'`` (exclusive),
            or ``'a'`` (append).
            Defaults to ``'a'`` for existing files, ``'w'`` for new files.

    Raises:
        TypeError:
            Name for a single ROI is not a string.
        ValueError:
            Multiple ROIs are written to a file that is not a ZIP file,
            or ``name`` is a string or has fewer items than ``roi``.

    """
    filename = os.fspath(filename)

    if isinstance(roi, ImagejRoi):
        if name is not None and not isinstance(name, str):
            msg = "'name' must be str for single ImagejRoi"
            raise TypeError(msg)
        return roi.tofile(filename, name=name, mode=mode)

    if filename[-4:].lower() != '.zip':
        msg = f'multiple ROIs can only be written to ZIP files: {filename!r}'
        raise ValueError(msg)

    if mode is None:
        mode = 'a' if os.path.exists(filename) else 'w'

    if name is not None:
        if isinstance(name, str):
            msg = "'name' is not an iterable of str"
            raise ValueError(msg)
        name = iter(name)

    import zipfile

    with zipfile.ZipFile(filename, mode) as zf:
        for r in roi:
            if name is None:
                n = r.name or r.autoname
            else:
                try:
                    n = next(name)
                except StopIteration:
                    msg = "'name' iterator has fewer items than 'roi'"
                    raise ValueError(msg) from None
            if not n:
                n = r.autoname
            n = n if n[-4:].lower() == '.roi' else n + '.roi'
            with zf.open(n, 'w') as fh:
                fh.write(r.tobytes())
    return None


class ROI_TYPE(enum.IntEnum):
    """ImageJ ROI types."""

    UNKNOWN = -1
    """Undocumented or unknown ROI type."""

    POLYGON = 0
    """Polygon with straight edges."""

    RECT = 1
    """Rectangle."""

    OVAL = 2
    """Oval/ellipse."""

    LINE = 3
    """Straight line."""

    FREELINE = 4
    """Freehand line."""

    POLYLINE = 5
    """Polyline with straight segments."""

    NOROI = 6
    """No ROI."""

    FREEHAND = 7
    """Freehand polygon."""

    TRACED = 8
    """Traced polygon."""

    ANGLE = 9
    """Angle measurement."""

    POINT = 10
    """Point or multi-point."""

    @classmethod
    @override
    def _missing_(cls, value: object) -> Self | None:
        if not isinstance(value, int | numpy.integer):
            return None
        obj = int.__new__(cls, int(value))
        obj._name_ = 'UNKNOWN'
        obj._value_ = int(value)
        return obj


class ROI_SUBTYPE(enum.IntEnum):
    """ImageJ ROI subtypes."""

    UNKNOWN = -1
    """Undocumented or unknown ROI subtype."""

    UNDEFINED = 0
    """No subtype specified."""

    TEXT = 1
    """Text overlay."""

    ARROW = 2
    """Arrow overlay."""

    ELLIPSE = 3
    """Ellipse (fitted)."""

    IMAGE = 4
    """Embedded image overlay."""

    ROTATED_RECT = 5
    """Rotated rectangle."""

    @classmethod
    @override
    def _missing_(cls, value: object) -> Self | None:
        if not isinstance(value, int | numpy.integer):
            return None
        obj = int.__new__(cls, int(value))
        obj._name_ = 'UNKNOWN'
        obj._value_ = int(value)
        return obj


class ROI_OPTIONS(enum.IntFlag):
    """ImageJ ROI options."""

    NONE = 0
    """No options."""

    SPLINE_FIT = 1
    """Spline fit enabled."""

    DOUBLE_HEADED = 2
    """Double-headed arrow."""

    OUTLINE = 4
    """Outline only (no fill)."""

    OVERLAY_LABELS = 8
    """Show overlay labels."""

    OVERLAY_NAMES = 16
    """Show overlay names."""

    OVERLAY_BACKGROUNDS = 32
    """Show overlay backgrounds."""

    OVERLAY_BOLD = 64
    """Bold overlay text."""

    SUB_PIXEL_RESOLUTION = 128
    """Subpixel resolution coordinates."""

    DRAW_OFFSET = 256
    """Draw with offset."""

    ZERO_TRANSPARENT = 512
    """Zero values transparent."""

    SHOW_LABELS = 1024
    """Show point labels."""

    SCALE_LABELS = 2048
    """Scale labels with zoom."""

    PROMPT_BEFORE_DELETING = 4096
    """Prompt before deletion."""

    SCALE_STROKE_WIDTH = 8192
    """Scale stroke width with zoom."""

    UNKNOWN_14 = 16384
    """Undocumented or unknown option (bit 14)."""

    UNKNOWN_15 = 32768
    """Undocumented or unknown option (bit 15)."""


class ROI_POINT_TYPE(enum.IntEnum):
    """ImageJ ROI point types."""

    UNKNOWN = -1
    """Undocumented or unknown point type."""

    HYBRID = 0
    """Hybrid marker (cross with dot)."""

    CROSS = 1
    """Cross/crosshair marker."""
    # CROSSHAIR = 1  # alias for CROSS in ImageJ, not needed here

    DOT = 2
    """Dot/circle marker (filled)."""

    CIRCLE = 3
    """Circle marker (outline)."""

    @classmethod
    @override
    def _missing_(cls, value: object) -> Self | None:
        if not isinstance(value, int | numpy.integer):
            return None
        obj = int.__new__(cls, int(value))
        obj._name_ = 'UNKNOWN'
        obj._value_ = int(value)
        return obj


class ROI_POINT_SIZE(enum.IntEnum):
    """ImageJ ROI point sizes."""

    UNKNOWN = -1
    """Undocumented or unknown point size."""

    TINY = 1
    """Tiny marker (1 pixel)."""

    SMALL = 3
    """Small marker (3 pixels)."""

    MEDIUM = 5
    """Medium marker (5 pixels)."""

    LARGE = 7
    """Large marker (7 pixels)."""

    EXTRA_LARGE = 11
    """Extra large marker (11 pixels)."""

    XXL = 17
    """XXL marker (17 pixels)."""

    XXXL = 25
    """XXXL marker (25 pixels)."""

    @classmethod
    @override
    def _missing_(cls, value: object) -> Self | None:
        if not isinstance(value, int | numpy.integer):
            return None
        obj = int.__new__(cls, int(value))
        obj._name_ = 'UNKNOWN'
        obj._value_ = int(value)
        return obj


ROI_COLOR_NONE = b'\x00\x00\x00\x00'
"""No color, as four zero bytes."""


@dataclass
class ImagejRoi:
    """ImageJ ROI."""

    byteorder: Literal['>', '<'] = '>'
    """Byte order, ``'>'`` for big-endian or ``'<'`` for little-endian."""

    roitype: ROI_TYPE = ROI_TYPE.POLYGON
    """ROI type (polygon, rect, oval, line, point, etc.)."""

    subtype: ROI_SUBTYPE = ROI_SUBTYPE.UNDEFINED
    """Subtype for specialized ROIs (text, arrow, ellipse, image, etc.)."""

    options: ROI_OPTIONS = ROI_OPTIONS.NONE
    """Bit flags for ROI options and features."""

    name: str = ''
    """ROI name."""

    props: str = ''
    """Properties string containing key:value pairs."""

    version: int = 229
    """File format version number."""

    top: int = 0
    """Bounding rectangle top coordinate."""

    left: int = 0
    """Bounding rectangle left coordinate."""

    bottom: int = 0
    """Bounding rectangle bottom coordinate."""

    right: int = 0
    """Bounding rectangle right coordinate."""

    n_coordinates: int = 0
    """Number of coordinate pairs."""

    stroke_width: int = 0
    """Stroke width in pixels.

    Also the point size of :py:attr:`~ROI_TYPE.POINT` ROIs with version 226+.
    See :py:attr:`ImagejRoi.point_size`.

    """

    shape_roi_size: int = 0
    """Composite shape data size in floats."""

    stroke_color: bytes = ROI_COLOR_NONE
    """Stroke/outline color as ARGB bytes."""

    fill_color: bytes = ROI_COLOR_NONE
    """Fill color as ARGB bytes."""

    arrow_style_or_aspect_ratio: int = 0
    """Arrow style, ellipse aspect ratio, or point type of POINT ROIs."""

    arrow_head_size: int = 0
    """Arrow head size in pixels."""

    rounded_rect_arc_size: int = 0
    """Arc size for rounded rectangle corners."""

    position: int = 0
    """Position in stack (1-based, 0 means not set)."""

    c_position: int = 0
    """Channel position (1-based, 0 means not set)."""

    z_position: int = 0
    """Z-slice position (1-based, 0 means not set)."""

    t_position: int = 0
    """Time frame position (1-based, 0 means not set)."""

    x1: float = 0.0
    """First X coordinate for line, ellipse, or rotated rectangle ROIs."""

    y1: float = 0.0
    """First Y coordinate for line, ellipse, or rotated rectangle ROIs."""

    x2: float = 0.0
    """Second X coordinate for line, ellipse, or rotated rectangle ROIs."""

    y2: float = 0.0
    """Second Y coordinate for line, ellipse, or rotated rectangle ROIs."""

    xd: float = 0.0
    """X coordinate for subpixel rectangles and ovals (double precision)."""

    yd: float = 0.0
    """Y coordinate for subpixel rectangles and ovals (double precision)."""

    widthd: float = 0.0
    """Width for subpixel rectangles and ovals (double precision)."""

    heightd: float = 0.0
    """Height for subpixel rectangles and ovals (double precision)."""

    overlay_label_color: bytes = ROI_COLOR_NONE
    """Overlay label color as ARGB bytes."""

    overlay_font_size: int = 0
    """Overlay label font size in points."""

    group: int = 0
    """Group number for grouping related ROIs."""

    image_opacity: int = 0
    """Opacity for image ROIs (0 to 255)."""

    image_size: int = 0
    """Embedded image data size in bytes."""

    image_data: bytes | None = None
    """Embedded image data for IMAGE subtype ROIs."""

    float_stroke_width: float = 0.0
    """Floating point stroke width for precise rendering."""

    text_size: int = 0
    """Text ROI font size in points."""

    text_style: int = 0
    """Text ROI font style flags (bold, italic, etc.)."""

    text_justification: int = 0
    """Text ROI alignment (left, center, right)."""

    text_draw_string_mode: bool = False
    """Text ROI drawn like ImageProcessor.drawString (drawStringMode)."""

    text_angle: float = 0.0
    """Text ROI rotation angle in degrees."""

    text_name: str = ''
    """Text ROI font name."""

    text: str = ''
    """Text ROI content."""

    counters: NDArray[numpy.uint8] | None = None
    """Counter values for each coordinate point."""

    counter_positions: NDArray[numpy.uint32] | None = None
    """Counter positions for each coordinate point."""

    integer_coordinates: NDArray[numpy.int32] | None = None
    """Integer coordinate pairs relative to bounding box."""

    subpixel_coordinates: NDArray[numpy.float32] | None = None
    """Floating point coordinate pairs for subpixel precision."""

    multi_coordinates: NDArray[numpy.float32] | None = None
    """Path data for composite shapes.

    Operations are ``MOVETO``, ``LINETO``, and ``CLOSE``.

    """

    @classmethod
    def frompoints(
        cls,
        points: ArrayLike | None = None,
        /,
        *,
        name: str | None = None,
        position: int | None = None,
        index: int | str | None = None,
        c: int | None = None,
        z: int | None = None,
        t: int | None = None,
    ) -> Self:
        """Return ImagejRoi instance from sequence of points.

        Use floating point coordinates for subpixel precision or values
        outside the range -5000..60535.

        A :py:attr:`~ROI_TYPE.FREEHAND` ROI
        with :py:attr:`~ROI_OPTIONS.OVERLAY_BACKGROUNDS`
        and :py:attr:`~ROI_OPTIONS.OVERLAY_LABELS`
        options is returned.

        Parameters:
            points:
                Coordinates of shape (n, 2) as x, y pairs.
                Coordinates are not set if ``None``.
            name:
                ROI name. Auto-generated if ``None``.
            position:
                Stack position (0-based). Stored as 1-based.
            index:
                Index for auto-generated ``name``.
            c:
                Channel position (0-based). Stored as 1-based.
            z:
                Z-slice position (0-based). Stored as 1-based.
            t:
                Time frame position (0-based). Stored as 1-based.

        Returns:
            ROI created from points.

        Raises:
            ValueError:
                Points are empty or not of shape (n, 2).

        """
        self = cls()
        if position is not None:
            self.position = position + 1
        if c is not None:
            self.c_position = c + 1
        if z is not None:
            self.z_position = z + 1
        if t is not None:
            self.t_position = t + 1
        if points is None:
            if name is not None:
                self.name = name
            return self

        self.roitype = ROI_TYPE.FREEHAND
        self.options = (
            ROI_OPTIONS.OVERLAY_BACKGROUNDS | ROI_OPTIONS.OVERLAY_LABELS
        )
        if name is None:
            if index is None:
                name = str(uuid.uuid1())
            else:
                name = f'F{self.t_position:02}-C{index}'
        self.name = name

        coords = numpy.array(points, copy=True)
        if coords.size == 0:
            msg = 'points array is empty'
            raise ValueError(msg)
        if coords.ndim != 2 or coords.shape[1] != 2:
            msg = f'invalid points array shape {coords.shape}, expected (n, 2)'
            raise ValueError(msg)
        if coords.dtype.kind == 'f' or (
            numpy.any(coords > 60535) or numpy.any(coords < -5000)
        ):
            self.options |= ROI_OPTIONS.SUB_PIXEL_RESOLUTION
            self.subpixel_coordinates = coords.astype(numpy.float32, copy=True)
            if coords.dtype.kind == 'f':
                # ImageJ/Java use floor(x+0.5), not banker's rounding
                coords = numpy.floor(coords + 0.5)

        coords = numpy.array(coords, dtype=numpy.int32)

        left_top = coords.min(axis=0)
        right_bottom = coords.max(axis=0)
        right_bottom += [1, 1]

        coords -= left_top
        self.integer_coordinates = coords
        self.n_coordinates = len(self.integer_coordinates)
        self.left = int(left_top[0])
        self.top = int(left_top[1])
        self.right = int(right_bottom[0])
        self.bottom = int(right_bottom[1])

        return self

    @classmethod
    def fromfile(
        cls,
        filename: os.PathLike[Any] | str,
        /,
        *,
        min_int_coord: int | None = None,
        maxsize: int = 268435456,  # 256 MB
    ) -> ImagejRoi | list[ImagejRoi]:
        """Return ImagejRoi instance from ROI, ZIP, or TIFF file.

        For ZIP or TIFF files, return a list of ImagejRoi.

        Parameters:
            filename:
                Path to ``.roi``, ``.zip``, or ``.tif`` file.
            min_int_coord:
                Minimum integer coordinate for unwrapping.
            maxsize:
                Maximum size in bytes of file or ZIP entry.

        Returns:
            ROI for ``.roi`` files, or list of ROIs for ``.zip`` and
            ``.tif`` files.

        Raises:
            ValueError:
                File or ZIP entry is larger than ``maxsize``,
                or data is not ImageJ ROI data.

        """
        filename = os.fspath(filename)
        if filename.lower().endswith(('.tif', '.tiff')):
            import tifffile

            with tifffile.TiffFile(filename) as tif:
                if tif.imagej_metadata is None:
                    msg = 'file does not contain ImagejRoi'
                    raise ValueError(msg)
                rois: list[bytes] = []
                if 'Overlays' in tif.imagej_metadata:
                    overlays = tif.imagej_metadata['Overlays']
                    if isinstance(overlays, tuple | list):
                        rois.extend(overlays)
                    else:
                        rois.append(overlays)
                if 'ROI' in tif.imagej_metadata:
                    roi = tif.imagej_metadata['ROI']
                    if isinstance(roi, tuple | list):
                        rois.extend(roi)
                    else:
                        rois.append(roi)
                return [
                    cls.frombytes(roi, min_int_coord=min_int_coord)
                    for roi in rois
                ]

        if filename[-4:].lower() == '.zip':
            import zipfile

            result = []
            with zipfile.ZipFile(filename) as zf:
                for info in zf.infolist():
                    if info.is_dir() or info.filename[-4:].lower() != '.roi':
                        continue
                    if info.file_size > maxsize:
                        msg = (
                            f'ZIP entry {info.filename!r} size '
                            f'{info.file_size} > {maxsize=}'
                        )
                        raise ValueError(msg)
                    with zf.open(info) as fh:
                        data = fh.read(maxsize + 1)
                    if len(data) > maxsize:
                        msg = f'ZIP entry {info.filename!r} > {maxsize=}'
                        raise ValueError(msg)
                    result.append(
                        cls.frombytes(data, min_int_coord=min_int_coord)
                    )
            return result

        with open(filename, 'rb') as fh:
            data = fh.read(maxsize + 1)
        if len(data) > maxsize:
            msg = f'file size > {maxsize=}'
            raise ValueError(msg)
        return cls.frombytes(data, min_int_coord=min_int_coord)

    @classmethod
    def frombytes(
        cls,
        data: Buffer,
        /,
        *,
        min_int_coord: int | None = None,
    ) -> ImagejRoi:
        """Return ImagejRoi instance from buffer.

        Parameters:
            data:
                ImageJ ROI data.
            min_int_coord:
                Minimum integer coordinate for unwrapping.

        Returns:
            ROI decoded from data.

        Raises:
            ValueError:
                Data is too short or not valid ImageJ ROI data.

        """
        data = memoryview(data)
        size = len(data)
        if size < 64:
            msg = f'ImageJ ROI data too short: {size} < 64 bytes'
            raise ValueError(msg)
        if data[:4].tobytes() != b'Iout':
            msg = f'not an ImageJ ROI {data[:4].tobytes()!r}'
            raise ValueError(msg)

        self = cls()

        (
            self.version,
            roitype,
            self.top,
            self.left,
            self.bottom,
            self.right,
            self.n_coordinates,
            # skip 16 bytes: x1,y1,x2,y2 or x,y,width,height or size
            self.stroke_width,
            self.shape_roi_size,
            self.stroke_color,
            self.fill_color,
            subtype,
            options,
            self.arrow_style_or_aspect_ratio,
            self.arrow_head_size,
            self.rounded_rect_arc_size,
            self.position,
            header2_offset,
        ) = struct.unpack_from(
            self.byteorder + 'hBxhhhhH16xhi4s4shHBBhii', data, 4
        )

        min_int_coord = ImagejRoi.min_int_coord(min_int_coord)

        # unwrap bounding box coordinates that are clearly wrapped
        if self.top < min_int_coord:
            self.top += 65536
        if self.bottom < min_int_coord:
            self.bottom += 65536
        if self.left < min_int_coord:
            self.left += 65536
        if self.right < min_int_coord:
            self.right += 65536

        # values in [min_int_coord, 0] may be wrapped or genuine negatives;
        # unwrap if that creates a valid bounding box
        # (bottom > top, right > left)
        if min_int_coord <= self.bottom <= 0 and self.bottom < self.top:
            self.bottom += 65536
        if min_int_coord <= self.right <= 0 and self.right < self.left:
            self.right += 65536

        self.roitype = ROI_TYPE(roitype)
        self.subtype = ROI_SUBTYPE(subtype)
        self.options = ROI_OPTIONS(options)

        if self.subpixelrect:
            self.xd, self.yd, self.widthd, self.heightd = struct.unpack_from(
                self.byteorder + 'ffff', data, 18
            )
        elif self.roitype == ROI_TYPE.LINE or (
            self.roitype == ROI_TYPE.FREEHAND
            and self.subtype in {ROI_SUBTYPE.ELLIPSE, ROI_SUBTYPE.ROTATED_RECT}
        ):
            self.x1, self.y1, self.x2, self.y2 = struct.unpack_from(
                self.byteorder + 'ffff', data, 18
            )
        elif self.n_coordinates == 0:
            self.n_coordinates = struct.unpack_from(
                self.byteorder + 'i', data, 18
            )[0]

        if 0 < header2_offset <= size - 52:
            (
                self.c_position,
                self.z_position,
                self.t_position,
                name_offset,
                name_length,
                self.overlay_label_color,
                self.overlay_font_size,
                self.group,
                self.image_opacity,
                self.image_size,
                self.float_stroke_width,
                roi_props_offset,
                roi_props_length,
                counters_offset,
            ) = struct.unpack_from(
                self.byteorder + '4xiiiii4shBBifiii', data, header2_offset
            )

            # handle extended group for version >= 229 (groups > 255)
            if self.version >= 229 and self.group == 0:
                group_offset = header2_offset + 52
                if group_offset + 2 <= size:
                    self.group = struct.unpack_from(
                        self.byteorder + 'H', data, group_offset
                    )[0]

            if name_offset > 0 and name_length > 0:
                name_end = name_offset + name_length * 2
                if name_end <= size:
                    self.name = str(
                        data[name_offset:name_end], encoding=self.utf16
                    )
                elif name_offset < size:
                    available = data[name_offset:]
                    if len(available) == name_length:
                        # name stored as Latin-1 instead of UTF-16
                        self.name = str(available, encoding='latin-1')
                    else:
                        n = (len(available) // 2) * 2
                        self.name = str(available[:n], encoding=self.utf16)
                    logger().warning(
                        f'ImagejRoi name exceeds data size: '
                        f'{name_end} > {size}'
                    )

            if roi_props_offset > 0 and roi_props_length > 0:
                props_end = roi_props_offset + roi_props_length * 2
                if props_end <= size:
                    self.props = str(
                        data[roi_props_offset:props_end], encoding=self.utf16
                    )
                else:
                    logger().warning(
                        f'ImagejRoi props exceeds data size: '
                        f'{props_end} > {size}'
                    )

            if counters_offset > 0 and (
                counters_offset + self.n_coordinates * 4 > size
            ):
                logger().warning(
                    f'ImagejRoi counters exceed data size: '
                    f'{counters_offset + self.n_coordinates * 4} > {size}'
                )
            elif counters_offset > 0:
                counters: NDArray[numpy.uint32] = numpy.frombuffer(
                    data,
                    dtype=self.byteorder + 'u4',
                    count=self.n_coordinates,
                    offset=counters_offset,
                )
                self.counters = (counters & 0xFF).astype(numpy.uint8)
                self.counter_positions = (counters >> 8).astype(
                    numpy.uint32, copy=False
                )

        if self.version >= 218 and self.subtype == ROI_SUBTYPE.TEXT:
            (
                self.text_size,
                style_and_justification,
                name_length,
                text_length,
            ) = struct.unpack_from(self.byteorder + 'iiii', data, 64)
            self.text_style = style_and_justification & 255
            self.text_justification = (style_and_justification >> 8) & 3
            self.text_draw_string_mode = bool(style_and_justification & 1024)
            off = 80
            self.text_name = str(
                data[off : off + name_length * 2], encoding=self.utf16
            )
            off += name_length * 2
            self.text = str(
                data[off : off + text_length * 2], encoding=self.utf16
            )
            if self.version >= 225:
                off += text_length * 2
                self.text_angle = struct.unpack_from(
                    self.byteorder + 'f', data, off
                )[0]

        elif self.version >= 221 and self.subtype == ROI_SUBTYPE.IMAGE:
            if 0 < self.image_size <= size - 64:
                self.image_data = data[64 : 64 + self.image_size].tobytes()
            else:
                logger().warning(
                    'ImagejRoi image data invalid: '
                    f'size={self.image_size}, data length={size}'
                )

        elif self.roitype in (
            ROI_TYPE.POLYGON,
            ROI_TYPE.FREEHAND,
            ROI_TYPE.TRACED,
            ROI_TYPE.POLYLINE,
            ROI_TYPE.FREELINE,
            ROI_TYPE.ANGLE,
            ROI_TYPE.POINT,
        ):
            self.integer_coordinates = (
                numpy.frombuffer(
                    data,
                    dtype=self.byteorder + 'i2',
                    count=self.n_coordinates * 2,
                    offset=64,
                )
                .reshape((self.n_coordinates, 2), order='F')
                .astype(numpy.int32)
            )

            # unwrap negative integer_coordinates (wrapped uint16 values)
            select = self.integer_coordinates < 0
            self.integer_coordinates[select] += 65536

            # equal bounds are either empty or span 65536 (wrapped)
            if self.n_coordinates > 0:
                extent = self.integer_coordinates.max(axis=0)
                if (
                    self.right == self.left
                    and min_int_coord <= self.right <= 0
                    and extent[0] > 0
                ):
                    self.right += 65536
                if (
                    self.bottom == self.top
                    and min_int_coord <= self.bottom <= 0
                    and extent[1] > 0
                ):
                    self.bottom += 65536

            if self.subpixelresolution:
                self.subpixel_coordinates = (
                    numpy.frombuffer(
                        data,
                        dtype=self.byteorder + 'f4',
                        count=self.n_coordinates * 2,
                        offset=64 + self.n_coordinates * 4,
                    )
                    .reshape((self.n_coordinates, 2), order='F')
                    .copy()
                )

        elif self.composite and self.roitype == ROI_TYPE.RECT:
            self.multi_coordinates = (
                numpy.frombuffer(
                    data,
                    dtype=self.byteorder + 'f4',
                    count=numpy.prod(self.shape_roi_size),
                    offset=64,
                )
                .reshape(self.shape_roi_size)
                .copy()
            )

        elif self.roitype not in (ROI_TYPE.RECT, ROI_TYPE.LINE, ROI_TYPE.OVAL):
            logger().warning(f'cannot handle ImagejRoi type {self.roitype!r}')

        return self

    def tofile(
        self,
        filename: os.PathLike[Any] | str,
        /,
        *,
        name: str | None = None,
        mode: Literal['w', 'x', 'a'] | None = None,
    ) -> None:
        """Write ImagejRoi to ROI or ZIP file.

        Existing ZIP files are opened for append by default.

        Parameters:
            filename:
                Path to output ``.roi`` or ``.zip`` file.
            name:
                ROI name for ZIP file entry.
            mode:
                File mode ``'w'``, ``'x'``, or ``'a'``.
                For ROI files, ``'x'`` fails if the file exists,
                else overwrites.

        Raises:
            FileExistsError:
                File exists and ``mode`` is ``'x'``.
            ValueError:
                ROI data is invalid, see :py:meth:`tobytes`.

        """
        filename = os.fspath(filename)
        if filename[-4:].lower() == '.zip':
            if name is None:
                name = self.name or self.autoname
            if name[-4:].lower() != '.roi':
                name += '.roi'
            if mode is None:
                mode = 'a' if os.path.exists(filename) else 'w'
            import zipfile

            with (
                zipfile.ZipFile(filename, mode) as zf,
                zf.open(name, 'w') as fh,
            ):
                fh.write(self.tobytes())
        else:
            with open(filename, 'xb' if mode == 'x' else 'wb') as fh:
                fh.write(self.tobytes())

    def tobytes(self) -> bytes:
        """Return ImagejRoi as bytes.

        Returns:
            Serialized ROI in ImageJ format.

        Raises:
            ValueError:
                Coordinate or counter arrays have invalid shape or length,
                or group is above 255 for version below 229.

        """
        result = [b'Iout']

        result.append(
            struct.pack(
                self.byteorder + 'hBxhhhhH',
                self.version,
                self.roitype.value,
                numpy.array(self.top).astype(numpy.int16),
                numpy.array(self.left).astype(numpy.int16),
                numpy.array(self.bottom).astype(numpy.int16),
                numpy.array(self.right).astype(numpy.int16),
                self.n_coordinates if self.n_coordinates < 2**16 else 0,
            )
        )

        if self.subpixelrect:
            result.append(
                struct.pack(
                    self.byteorder + 'ffff',
                    self.xd,
                    self.yd,
                    self.widthd,
                    self.heightd,
                )
            )
        elif self.roitype == ROI_TYPE.LINE or (
            self.roitype == ROI_TYPE.FREEHAND
            and self.subtype in {ROI_SUBTYPE.ELLIPSE, ROI_SUBTYPE.ROTATED_RECT}
        ):
            result.append(
                struct.pack(
                    self.byteorder + 'ffff', self.x1, self.y1, self.x2, self.y2
                )
            )
        elif self.n_coordinates >= 2**16:
            result.append(
                struct.pack(self.byteorder + 'i12x', self.n_coordinates)
            )
        else:
            result.append(b'\x00' * 16)

        result.append(
            struct.pack(
                self.byteorder + 'hi4s4shHBBhi',
                self.stroke_width,
                self.shape_roi_size,
                self.stroke_color,
                self.fill_color,
                self.subtype.value,
                self.options.value,
                self.arrow_style_or_aspect_ratio,
                self.arrow_head_size,
                self.rounded_rect_arc_size,
                self.position,
            )
        )

        extradata = b''
        utf16 = self.utf16

        if self.version >= 218 and self.subtype == ROI_SUBTYPE.TEXT:
            style_and_justification = self.text_style
            style_and_justification |= self.text_justification << 8
            if self.text_draw_string_mode:
                style_and_justification |= 1024
            text_name = self.text_name.encode(utf16)
            text = self.text.encode(utf16)
            extradata = struct.pack(
                self.byteorder + 'iiii',
                self.text_size,
                style_and_justification,
                len(text_name) // 2,
                len(text) // 2,
            )
            extradata += text_name
            extradata += text
            extradata += struct.pack(self.byteorder + 'f', self.text_angle)

        elif self.version >= 221 and self.subtype == ROI_SUBTYPE.IMAGE:
            if self.image_data is not None:
                extradata = self.image_data
            else:
                logger().warning(
                    'ImagejRoi IMAGE subtype but image_data is None'
                )

        elif self.roitype in (
            ROI_TYPE.POLYGON,
            ROI_TYPE.FREEHAND,
            ROI_TYPE.TRACED,
            ROI_TYPE.POLYLINE,
            ROI_TYPE.FREELINE,
            ROI_TYPE.ANGLE,
            ROI_TYPE.POINT,
        ):
            integer_coordinates = self.integer_coordinates
            if (
                integer_coordinates is None
                and self.subpixel_coordinates is not None
            ):
                # readers expect integer coordinates before subpixel ones
                integer_coordinates = (
                    numpy.floor(
                        self.subpixel_coordinates.astype(numpy.float64) + 0.5
                    )
                    - [self.left, self.top]
                ).astype(numpy.int32)
            if integer_coordinates is not None:
                if integer_coordinates.shape != (self.n_coordinates, 2):
                    msg = (
                        'integer_coordinates.shape '
                        f'{integer_coordinates.shape} '
                        f'!= ({self.n_coordinates}, 2)'
                    )
                    raise ValueError(msg)
                coord = integer_coordinates.astype(
                    self.byteorder + 'i2', copy=False
                )
                extradata = coord.tobytes(order='F')
            if self.subpixel_coordinates is not None:
                if self.subpixel_coordinates.shape != (self.n_coordinates, 2):
                    msg = (
                        'subpixel_coordinates.shape '
                        f'{self.subpixel_coordinates.shape} '
                        f'!= ({self.n_coordinates}, 2)'
                    )
                    raise ValueError(msg)
                coord = self.subpixel_coordinates.astype(
                    self.byteorder + 'f4', copy=False
                )
                extradata += coord.tobytes(order='F')

        elif self.composite and self.roitype == ROI_TYPE.RECT:
            assert self.multi_coordinates is not None
            coord = self.multi_coordinates.astype(
                self.byteorder + 'f4', copy=False
            )
            extradata += coord.tobytes()

        header2_offset = 64 + len(extradata)
        result.append(struct.pack(self.byteorder + 'i', header2_offset))
        result.append(extradata)

        offset = header2_offset + 64
        name = self.name.encode(utf16)
        name_length = len(name) // 2
        name_offset = offset if name_length > 0 else 0
        offset += len(name)
        props = self.props.encode(utf16)
        roi_props_length = len(props) // 2
        roi_props_offset = offset if roi_props_length > 0 else 0
        offset += len(props)
        counters_offset = offset if self.counters is not None else 0

        if self.group > 255 and self.version < 229:
            msg = f'group {self.group} > 255 requires version >= 229'
            raise ValueError(msg)

        # group byte is 0 if an extended group follows
        group_byte = (
            0 if self.version >= 229 and self.group > 255 else self.group
        )

        result.append(
            struct.pack(
                self.byteorder + '4xiiiii4shBBifiii',
                self.c_position,
                self.z_position,
                self.t_position,
                name_offset,
                name_length,
                self.overlay_label_color,
                self.overlay_font_size,
                group_byte,
                self.image_opacity,
                self.image_size,
                self.float_stroke_width,
                roi_props_offset,
                roi_props_length,
                counters_offset,
            )
        )

        if self.version >= 229 and self.group > 255:
            result.append(struct.pack(self.byteorder + 'H', self.group))
            result.append(b'\x00' * 10)
        else:
            result.append(b'\x00' * 12)

        if name_length > 0:
            result.append(name)
        if roi_props_length > 0:
            result.append(props)
        if self.counters is not None:
            if len(self.counters) != self.n_coordinates:
                msg = (
                    f'len(counters) {len(self.counters)} '
                    f'!= n_coordinates {self.n_coordinates}'
                )
                raise ValueError(msg)
            counters = numpy.asarray(
                self.counters, dtype=self.byteorder + 'u4'
            )
            if self.counter_positions is not None:
                if len(self.counter_positions) != self.n_coordinates:
                    msg = (
                        'len(counter_positions) '
                        f'{len(self.counter_positions)} '
                        f'!= n_coordinates {self.n_coordinates}'
                    )
                    raise ValueError(msg)
                indices = numpy.asarray(
                    self.counter_positions, dtype=self.byteorder + 'u4'
                )
                counters = counters & 0xFF | indices << 8
                counters = counters.astype(self.byteorder + 'u4', copy=False)
            result.append(counters.tobytes())

        return b''.join(result)

    def plot(
        self,
        ax: Axes | None = None,
        *,
        rois: Iterable[ImagejRoi] | None = None,
        title: str | None = None,
        bounds: bool = False,
        invert_yaxis: bool | None = None,
        show: bool = True,
        **kwargs: Any,
    ) -> None:
        """Plot draft of coordinates using matplotlib.

        Coordinates are shifted to the ``matplotlib`` imshow convention,
        where pixel centers are at integer positions.
        ROIs without stored color are drawn in ImageJ's default yellow.
        Pass ``color=None`` to use the ``matplotlib`` color cycle instead.

        Parameters:
            ax:
                Matplotlib axes to plot on.
                By default, a new figure is created.
            rois:
                Multiple ROIs to plot together.
            title:
                Figure title.
            bounds:
                Show bounding rectangle.
            invert_yaxis:
                Invert Y axis. By default, determined automatically.
            show:
                Call ``matplotlib.pyplot.show``.
            **kwargs:
                Arguments passed to ``matplotlib`` plot functions.

        """
        fig: Any
        roitype = self.roitype
        subtype = self.subtype
        is_line = roitype in {
            ROI_TYPE.LINE,
            ROI_TYPE.POLYLINE,
            ROI_TYPE.FREELINE,
            ROI_TYPE.ANGLE,
            ROI_TYPE.POINT,
        }
        # ImageJ area ROI coordinates are pixel corners, others pixel centers
        offset = 0.0 if is_line else -0.5

        if ax is None:
            from matplotlib import pyplot
            from matplotlib.patches import Rectangle

            fig, ax = pyplot.subplots()
            ax.set_aspect('equal')
            ax.set_facecolor((0.8, 0.8, 0.8))
            if title is None:
                fig.suptitle(f'{self.name!r}')
            else:
                fig.suptitle(title)
            if bounds and rois is None:
                ax.set_title(f'{roitype.name} {subtype.name}')
                ax.add_patch(
                    Rectangle(
                        (self.left + offset, self.top + offset),
                        self.right - self.left,
                        self.bottom - self.top,
                        linewidth=1,
                        edgecolor='0.9',
                        facecolor='none',
                    )
                )
            if invert_yaxis is None:
                invert_yaxis = True
        else:
            fig = None
            if invert_yaxis is None:
                invert_yaxis = False

        if rois is not None:
            for roi in rois:
                roi.plot(ax=ax, **kwargs)
            if invert_yaxis:
                ax.invert_yaxis()
            if show:
                from matplotlib import pyplot

                pyplot.show()
            return

        filled = False
        if 'color' not in kwargs and 'c' not in kwargs:
            fill_color = self._rgba(self.fill_color)
            if (
                fill_color is not None
                and not is_line
                and subtype not in {ROI_SUBTYPE.TEXT, ROI_SUBTYPE.IMAGE}
            ):
                # ImageJ draws filled area ROIs without outline
                kwargs['color'] = fill_color
                filled = True
            else:
                stroke_color = self._rgba(self.stroke_color)
                kwargs['color'] = (
                    stroke_color if stroke_color is not None else '#ffff00'
                )
        if 'linewidth' not in kwargs and 'lw' not in kwargs:
            # TODO: use data units
            if self.float_stroke_width > 0.0:
                kwargs['linewidth'] = self.float_stroke_width
            elif self.stroke_width > 0:
                kwargs['linewidth'] = self.stroke_width
        if roitype == ROI_TYPE.POINT:
            if 'marker' not in kwargs:
                # map point type to matplotlib marker
                if self.version >= 226:
                    match self.point_type:
                        case ROI_POINT_TYPE.HYBRID:
                            kwargs['marker'] = '+'  # no exact hybrid marker
                        case ROI_POINT_TYPE.DOT:
                            kwargs['marker'] = 'o'
                        case ROI_POINT_TYPE.CIRCLE:
                            kwargs['marker'] = 'o'
                            kwargs['markerfacecolor'] = 'none'
                        case ROI_POINT_TYPE.CROSS:
                            kwargs['marker'] = '+'
                        case _:
                            kwargs['marker'] = 'x'
                else:
                    kwargs['marker'] = 'x'
            if 'linestyle' not in kwargs:
                kwargs['linestyle'] = ''
            # use point_size if available (version 226+)
            if (
                'markersize' not in kwargs
                and 'ms' not in kwargs
                and self.version >= 226
                and self.point_size > 0
            ):
                kwargs['markersize'] = self.point_size * 2

        match (roitype, subtype):
            case (ROI_TYPE.LINE, ROI_SUBTYPE.ARROW):
                line = self.coordinates()
                x, y = line[0]
                dx, dy = line[1] - line[0]
                if 'head_width' not in kwargs and self.arrow_head_size > 0:
                    kwargs['head_width'] = self.arrow_head_size
                kwargs['length_includes_head'] = True
                ax.arrow(x, y, dx, dy, **kwargs)
                if self.options & ROI_OPTIONS.DOUBLE_HEADED:
                    x, y = line[1]
                    ax.arrow(x, y, -dx, -dy, **kwargs)
            case (ROI_TYPE.RECT, ROI_SUBTYPE.TEXT):
                coordslist = self.coordinates(multi=True)
                if coordslist and len(coordslist[0]) >= 3:
                    coords = coordslist[0] + offset
                    # matplotlib Text does not support line widths
                    kwargs.pop('linewidth', None)
                    kwargs.pop('lw', None)
                    if 'fontsize' not in kwargs and self.text_size > 0:
                        kwargs['fontsize'] = self.text_size
                    text = ax.text(
                        coords[1][0],
                        coords[1][1],
                        self.text,
                        va='center_baseline',
                        rotation=self.text_angle,
                        rotation_mode='anchor',
                        **kwargs,
                    )
                    scale_text(text, width=abs(coords[2, 0] - coords[0, 0]))
                # ax.plot(
                #     coords[:, 0],
                #     coords[:, 1],
                #     linewidth=1,
                #     color=kwargs.get('color', 0.9),
                #     ls=':',
                # )
            case (ROI_TYPE.RECT, ROI_SUBTYPE.IMAGE):
                if self.image is not None:
                    alpha = self.image_opacity / 255.0
                    ax.imshow(
                        self.image,
                        extent=(
                            self.left + offset,
                            self.right + offset,
                            self.bottom + offset,
                            self.top + offset,
                        ),
                        alpha=alpha if alpha > 0 else 1.0,
                        origin='upper',
                        interpolation='nearest',
                        **{
                            k: v
                            for k, v in kwargs.items()
                            if k in {'cmap', 'vmin', 'vmax'}
                        },
                    )
            case _:
                coordslist = [c + offset for c in self.coordinates(multi=True)]
                if roitype in {
                    ROI_TYPE.POLYGON,
                    ROI_TYPE.FREEHAND,
                    ROI_TYPE.TRACED,
                }:
                    coordslist = [
                        numpy.concatenate([c, c[:1]]) if len(c) > 1 else c
                        for c in coordslist
                    ]
                if filled:
                    from matplotlib.patches import PathPatch
                    from matplotlib.path import Path

                    path = Path.make_compound_path(
                        *(Path(c) for c in coordslist if len(c) > 0)
                    )
                    ax.add_patch(PathPatch(path, **kwargs))
                else:
                    for coords in coordslist:
                        ax.plot(coords[:, 0], coords[:, 1], **kwargs)

        # integer limits might be bogus
        if (
            self.left < self.right
            and self.top < self.bottom
            and self.left > -256
            and self.left < 24576
            and self.bottom > -256
            and self.bottom < 24576
            and self.right > -256
            and self.right < 24576
            and self.top > -256
            and self.top < 24576
        ):
            ax.plot(self.left + offset, self.bottom + offset, '')
            ax.plot(self.right + offset, self.top + offset, '')

        if invert_yaxis:
            ax.invert_yaxis()

        if show and fig is not None:
            pyplot.show()

    def coordinates(
        self,
        *,
        multi: bool = False,
    ) -> NDArray[Any] | list[NDArray[Any]]:
        """Return x, y coordinates as NumPy array for display.

        Parameters:
            multi:
                Return list of coordinate arrays for composite shapes.

        Returns:
            Coordinates of shape (n, 2) as x, y pairs,
            or list of such arrays if ``multi=True``.

        """
        coords: Any
        if self.subpixel_coordinates is not None:
            coords = self.subpixel_coordinates.copy()
        elif self.integer_coordinates is not None:
            coords = self.integer_coordinates + [  # noqa: RUF005
                self.left,
                self.top,
            ]
        elif self.multi_coordinates is not None:
            coordslist = self.path2coords(self.multi_coordinates)
            if not multi:
                if not coordslist:
                    return numpy.empty((0, 2), dtype=numpy.float32)
                return max(coordslist, key=lambda x: x.size)
            return coordslist
        elif self.roitype == ROI_TYPE.LINE:
            coords = numpy.array(
                [[self.x1, self.y1], [self.x2, self.y2]], numpy.float32
            )
        elif self.subpixelrect and self.roitype == ROI_TYPE.OVAL:
            coords = oval(
                [
                    [self.xd, self.yd],
                    [self.xd + self.widthd, self.yd + self.heightd],
                ]
            )
        elif self.subpixelrect and self.roitype == ROI_TYPE.RECT:
            left = self.xd
            top = self.yd
            right = self.xd + self.widthd
            bottom = self.yd + self.heightd
            coords = numpy.array(
                [
                    [left, top],
                    [left, bottom],
                    [right, bottom],
                    [right, top],
                    [left, top],
                ],
                numpy.float32,
            )
        elif self.roitype == ROI_TYPE.OVAL:
            coords = oval([[self.left, self.top], [self.right, self.bottom]])
        elif self.roitype == ROI_TYPE.RECT:
            coords = numpy.array(
                [
                    [self.left, self.top],
                    [self.left, self.bottom],
                    [self.right, self.bottom],
                    [self.right, self.top],
                    [self.left, self.top],
                ],
                numpy.float32,
            )
        else:
            coords = numpy.empty((0, 2), dtype=self.byteorder + 'i4')
        return [coords] if multi else coords

    def hexcolor(self, b: bytes, /, default: str | None = None) -> str | None:
        """Return color as hex triplet, or default if not set.

        Parameters:
            b:
                Color as four ARGB bytes.
            default:
                Value to return if color is not set.

        Returns:
            Color as ``'#rrggbb'``, or ``default`` if not set.

        Raises:
            ValueError:
                Color is not four bytes.

        """
        if b == ROI_COLOR_NONE:
            return default
        if len(b) != 4:
            msg = f'color bytes must be length 4, got {len(b)}'
            raise ValueError(msg)
        if self.byteorder == '>':
            return f'#{b[1]:02x}{b[2]:02x}{b[3]:02x}'
        return f'#{b[2]:02x}{b[1]:02x}{b[0]:02x}'

    def _rgba(self, b: bytes, /) -> tuple[float, float, float, float] | None:
        """Return ARGB color bytes as RGBA floats or None if not set."""
        if b == ROI_COLOR_NONE:
            return None
        a, r, g, b_ = b if self.byteorder == '>' else b[::-1]
        return (r / 255.0, g / 255.0, b_ / 255.0, a / 255.0)

    @staticmethod
    def path2coords(
        multi_coordinates: NDArray[numpy.float32], /
    ) -> list[NDArray[numpy.float32]]:
        """Return list of coordinate arrays from 2D geometric path.

        Parameters:
            multi_coordinates:
                Path data with ``MOVETO``, ``LINETO``, ``CLOSE`` operations.

        Returns:
            Coordinates of each path segment.

        """
        coordinates: list[NDArray[numpy.float32]] = []
        points: list[tuple[float, float]] = []
        path: list[float] = multi_coordinates.tolist()
        n = 0
        m = 0

        if not path:
            return coordinates

        while n < len(path):
            op = int(path[n])
            if op == 0:
                # MOVETO
                if n > 0:
                    coordinates.append(
                        numpy.array(points, dtype=numpy.float32)
                    )
                    points = []
                points.append((path[n + 1], path[n + 2]))
                m = len(points) - 1
                n += 3
            elif op == 1:
                # LINETO
                points.append((path[n + 1], path[n + 2]))
                n += 3
            elif op == 4:
                # CLOSE
                if not points:
                    msg = 'CLOSE operation without any points'
                    raise RuntimeError(msg)
                points.append(points[m])
                n += 1
            elif op == 2 or op == 3:  # noqa: PLR1714
                # QUADTO or CUBICTO
                msg = f'PathIterator command {op!r} not supported'
                raise NotImplementedError(msg)
            else:
                msg = f'invalid PathIterator command {op!r}'
                raise RuntimeError(msg)

        if points:
            coordinates.append(numpy.array(points, dtype=numpy.float32))
        return coordinates

    @staticmethod
    def min_int_coord(value: int | None = None, /) -> int:
        """Return minimum integer coordinate value.

        The default, ``-5000``, is used by ImageJ.
        A value of ``-32768`` means to use int16 range, ``0`` uint16 range.

        Parameters:
            value:
                Minimum coordinate value in range -32768 to 0.
                Defaults to ``-5000``.

        Returns:
            Minimum integer coordinate for unwrapping.

        Raises:
            ValueError:
                Value is outside -32768 to 0.

        """
        if value is None:
            return -5000
        if -32768 <= value <= 0:
            return int(value)
        msg = f'{value=} out of range'
        raise ValueError(msg)

    @property
    def composite(self) -> bool:
        """ROI is composite shape."""
        return self.shape_roi_size > 0

    @property
    def subpixelresolution(self) -> bool:
        """ROI has subpixel resolution."""
        return self.version >= 222 and bool(
            self.options & ROI_OPTIONS.SUB_PIXEL_RESOLUTION
        )

    @property
    def drawoffset(self) -> bool:
        """ROI has draw offset."""
        return self.subpixelresolution and bool(
            self.options & ROI_OPTIONS.DRAW_OFFSET
        )

    @property
    def subpixelrect(self) -> bool:
        """ROI has subpixel rectangle."""
        return (
            self.version >= 223
            and self.subpixelresolution
            and self.roitype in (ROI_TYPE.RECT, ROI_TYPE.OVAL)
        )

    @property
    def autoname(self) -> str:
        """Name generated from positions."""
        y = self.top + (self.bottom - self.top) // 2
        x = self.left + (self.right - self.left) // 2
        name = f'{y:05}-{x:05}'
        if self.counter_positions is not None:
            tzc = int(self.counter_positions.max())
            name = f'{tzc:05}-' + name
        return name

    @property
    def point_type(self) -> ROI_POINT_TYPE:
        """Point type of POINT ROIs with version 226+.

        Maps to the :py:attr:`arrow_style_or_aspect_ratio` attribute.
        Only meaningful for :py:attr:`ROI_TYPE.POINT`.

        """
        return ROI_POINT_TYPE(self.arrow_style_or_aspect_ratio)

    @point_type.setter
    def point_type(self, value: int | ROI_POINT_TYPE, /) -> None:
        if not isinstance(value, ROI_POINT_TYPE):
            value = ROI_POINT_TYPE(value)
        self.arrow_style_or_aspect_ratio = value.value

    @property
    def point_size(self) -> ROI_POINT_SIZE:
        """Point size of POINT ROIs with version 226+.

        Maps to the :py:attr:`stroke_width` attribute.
        Only meaningful for :py:attr:`ROI_TYPE.POINT`.

        """
        return ROI_POINT_SIZE(self.stroke_width)

    @point_size.setter
    def point_size(self, value: int | ROI_POINT_SIZE, /) -> None:
        if not isinstance(value, ROI_POINT_SIZE):
            value = ROI_POINT_SIZE(value)
        self.stroke_width = value.value

    @property
    def image(self) -> NDArray[Any] | None:
        """Decoded image array for IMAGE subtype ROIs, if any.

        Image is ``None`` if no image data is stored in file
        or decoding failed.

        """
        if self.image_data is None:
            return None
        try:
            # TODO: is image data always TIFF?
            from imagecodecs import tiff_decode

            return tiff_decode(self.image_data)
        except Exception as exc:
            logger().warning(f'ImagejRoi failed to decode image data: {exc}')
        return None

    @image.setter
    def image(self, value: NDArray[Any] | None, /) -> None:
        if value is None:
            self.image_data = None
            self.image_size = 0
            return

        if value.ndim == 3:
            if value.shape[2] not in {3, 4}:
                msg = 'RGB image must have 3 or 4 channels'
                raise ValueError(msg)
            if value.dtype.char != 'B':
                msg = f'invalid RGB dtype={value.dtype} != uint8'
                raise ValueError(msg)
        elif value.ndim == 2:
            if value.dtype.char not in {'B', 'H', 'f'}:
                msg = f'invalid grayscale dtype={value.dtype}'
                raise ValueError(msg)
        else:
            msg = 'image array must be 2D (grayscale) or 3D (RGB/RGBA)'
            raise ValueError(msg)

        self.right = self.left + value.shape[1]
        self.bottom = self.top + value.shape[0]

        from imagecodecs import tiff_encode

        encoded = tiff_encode(value, description='ImageJ=1.11a name=')
        assert isinstance(encoded, bytes)
        self.image_data = encoded
        self.image_size = len(self.image_data)

    @property
    def properties(self) -> dict[str, Any]:
        """Decoded :py:attr:`props` field as dictionary."""
        val: Any
        props = {}
        for line in self.props.splitlines():
            if ':' in line:
                key, val = line.split(':', 1)
                key = key.strip()
                val = val.strip()
                if val == 'true':
                    val = True
                elif val == 'false':
                    val = False
                else:
                    try:
                        val = int(val)
                    except ValueError:
                        with contextlib.suppress(ValueError):
                            val = float(val)
                props[key] = val
        return props

    @properties.setter
    def properties(self, value: dict[str, Any], /) -> None:
        lines = []
        for item in sorted(value.items()):
            key, val = item
            if isinstance(val, bool):
                val = 'true' if val else 'false'
            # TODO: does float need specific format?
            lines.append(f'{key}: {val}\n')
        self.props = ''.join(lines)

    @property
    def utf16(self) -> str:
        """UTF-16 codec depending on byte order."""
        return 'utf-16' + ('be' if self.byteorder == '>' else 'le')

    @override
    def __hash__(self) -> int:
        """Return hash of serialized ImagejRoi.

        The hash changes when the instance is modified. Do not modify
        instances while they are used in sets or as dict keys.

        """
        return hash(
            (
                self.tobytes(),
                self.left,
                self.top,
                self.right,
                self.bottom,
            )
        )

    @override
    def __eq__(self, other: object) -> bool:
        """Return ``True`` if two ROIs serialize to the same bytes and bounds.

        ROIs with different byte order compare unequal.

        """
        return (
            isinstance(other, ImagejRoi)
            and self.tobytes() == other.tobytes()
            and self.left == other.left
            and self.top == other.top
            and self.right == other.right
            and self.bottom == other.bottom
        )

    @override
    def __repr__(self) -> str:
        info = [f'{self.__class__.__name__}(']
        for name, value in self.__dict__.items():
            if isinstance(value, numpy.ndarray):
                v = repr(value).replace('    ', ' ')
                v = v.replace('([[', '([\n    [')
                info.append(f'{name}=numpy.{v},')
            elif value == getattr(ImagejRoi, name):
                pass
            elif isinstance(value, enum.Enum):
                info.append(f'{name}={enumstr(value)},')
            else:
                info.append(f'{name}={value!r},')
        return indent(*info, end='\n)')


def scale_text(
    text: Any,
    width: float,
    *,
    offset: tuple[float, float] | None = None,
) -> None:
    """Scale matplotlib text to width in data coordinates.

    Parameters:
        text:
            Text to scale.
        width:
            Target width in data coordinates.
        offset:
            Additional offset in x and y, in points.

    """
    from matplotlib.patheffects import AbstractPathEffect
    from matplotlib.transforms import Affine2D, Bbox

    class TextScaler(AbstractPathEffect):
        def __init__(
            self,
            text: Any,
            width: float,
            offset: tuple[float, float] | None = None,
        ) -> None:
            if offset is None:
                offset = (0.0, 0.0)
            super().__init__(offset)
            self._text = text
            self._width = width
            self._xyoffset = offset

        @override
        def draw_path(
            self,
            renderer: Any,
            gc: Any,
            tpath: Any,
            affine: Any,
            rgbFace: Any = None,
        ) -> None:
            ax = self._text.axes
            renderer = ax.get_figure().canvas.get_renderer()
            bbox = self._text.get_window_extent(renderer=renderer)
            bbox = Bbox(ax.transData.inverted().transform(bbox))
            if self._width > 0 and bbox.width > 0:
                scale = self._width / bbox.width
                affine = affine.from_values(scale, 0, 0, scale, 0, 0) + affine
            affine += Affine2D().translate(
                *map(renderer.points_to_pixels, self._xyoffset)
            )
            renderer.draw_path(gc, tpath, affine, rgbFace)

    text.set_path_effects([TextScaler(text, width, offset)])


def oval(rect: ArrayLike, /, points: int = 33) -> NDArray[numpy.float32]:
    """Return coordinates of oval inscribed in bounding rectangle.

    Parameters:
        rect:
            Bounding rectangle as ``[[left, top], [right, bottom]]``.
        points:
            Number of points to generate around oval.

    Returns:
        Coordinates of shape (points, 2) as x, y pairs.

    """
    arr = numpy.asarray(rect, dtype=numpy.float32)
    c = numpy.linspace(0.0, 2.0 * numpy.pi, num=points, dtype=numpy.float32)
    c = numpy.array([numpy.cos(c), numpy.sin(c)]).T
    r = arr[1] - arr[0]
    r /= 2.0
    c *= r
    c += arr[0] + r
    return c


def indent(*args: Any, sep: str = '', end: str = '') -> str:
    """Return joined string representations of objects with indented lines.

    Parameters:
        *args:
            Objects to join and indent.
        sep:
            Separator between objects.
        end:
            String appended at end.

    Returns:
        Joined and indented text.

    """
    text: str = (sep + '\n').join(
        arg if isinstance(arg, str) else repr(arg) for arg in args
    )
    return (
        '\n'.join(
            ('    ' + line if line else line)
            for line in text.splitlines()
            if line
        )[4:]
        + end
    )


def enumstr(v: enum.Enum | None, /) -> str:
    """Return IntEnum or IntFlag as str.

    Parameters:
        v:
            Enum value to convert to string.

    Returns:
        Representation of enum value.

    """
    # repr() and str() of enums are type, value, and version dependent
    if v is None:
        return 'None'
    # return f'{v.__class__.__name__}({v.value})'
    s = repr(v)
    s = s[1:].split(':', 1)[0]
    if 'UNKNOWN' in s:
        s = f'{v.__class__.__name__}({v.value})'
    elif '|' in s:
        # IntFlag combination
        s = s.replace('|', ' | ' + v.__class__.__name__ + '.')
    elif not hasattr(v, 'name') or v.name is None:
        s = f'{v.__class__.__name__}({v.value})'
    return s


def logger() -> logging.Logger:
    """Return logger for roifile module.

    Returns:
        Logger named ``'roifile'``.

    """
    return logging.getLogger('roifile')


def main(argv: list[str] | None = None) -> int:
    """Run command line interface.

    Show all ImageJ ROIs in file or all files in directory::

        python -m roifile file_or_directory

    Parameters:
        argv:
            Command line arguments including program name.
            By default, use ``sys.argv``.

    Returns:
        Exit status code, ``0`` for success.

    """
    from glob import glob

    if argv is None:
        argv = sys.argv

    extensions = ('roi', 'zip', 'tif', 'tiff')
    files = []
    if len(argv) == 1:
        for ext in extensions:
            files += glob(f'*.{ext}')
    for arg in argv[1:]:
        if '*' in arg:
            files += glob(arg)
        elif os.path.isdir(arg):
            for ext in extensions:
                files += glob(f'{arg}/*.{ext}')
        else:
            files.append(arg)

    for filename in files:
        print(filename)  # noqa: T201
        try:
            rois = ImagejRoi.fromfile(filename)
            title = os.path.split(filename)[-1]
            if isinstance(rois, list):
                for roi in rois:
                    print(roi, '\n')  # noqa: T201
                    if sys.flags.dev_mode:
                        assert roi == ImagejRoi.frombytes(roi.tobytes())
                if rois:
                    rois[0].plot(rois=rois, title=title)
            else:
                print(rois, '\n')  # noqa: T201
                if sys.flags.dev_mode:
                    assert rois == ImagejRoi.frombytes(rois.tobytes())
                rois.plot(title=title)
        except Exception as exc:
            if sys.flags.dev_mode:
                raise
            print(filename, exc)  # noqa: T201
            continue
    return 0


if __name__ == '__main__':
    sys.exit(main())
