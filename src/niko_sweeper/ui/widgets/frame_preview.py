"""Image label that keeps a cropped frame readable at any panel size."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPixmap, QResizeEvent
from PySide6.QtWidgets import QLabel, QWidget

RGB_NDIM = 3
RGB_CHANNELS = 3
DEFAULT_PLACEHOLDER = "Frame preview appears here."


def image_to_pixmap(image: np.ndarray) -> QPixmap:
    """Convert an RGB ``uint8`` array to a detached pixmap.

    Raises:
        ValueError: If ``image`` is not a three-channel RGB array.
    """
    if image.ndim != RGB_NDIM or image.shape[2] != RGB_CHANNELS:
        raise ValueError(f"expected an RGB image, got shape {image.shape}")
    contiguous = np.ascontiguousarray(image, dtype=np.uint8)
    height, width = contiguous.shape[:2]
    qimage = QImage(
        contiguous.data,
        width,
        height,
        int(contiguous.strides[0]),
        QImage.Format.Format_RGB888,
    )
    return QPixmap.fromImage(qimage.copy())


class FramePreview(QLabel):
    """A label that shows a frame scaled to fit or a short placeholder message."""

    def __init__(
        self,
        placeholder: str = DEFAULT_PLACEHOLDER,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(placeholder, parent)
        self._placeholder = placeholder
        self._source: QPixmap | None = None
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(280, 190)
        self.setWordWrap(True)
        self.setProperty("tone", "muted")

    @property
    def source_pixmap(self) -> QPixmap | None:
        """Return the unscaled image, if any."""
        return self._source

    def set_image(self, image: np.ndarray) -> None:
        """Show an RGB frame, scaled to the current label size."""
        self._source = image_to_pixmap(image)
        self.setProperty("tone", "")
        self._rescale()

    def set_placeholder(self, text: str = DEFAULT_PLACEHOLDER) -> None:
        """Remove the image and show ``text``."""
        self._source = None
        self.clear()
        self.setText(text)
        self.setProperty("tone", "muted")

    def clear_image(self) -> None:
        """Remove the image and restore the original placeholder."""
        self.set_placeholder(self._placeholder)

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        self._rescale()

    def _rescale(self) -> None:
        if self._source is None or self._source.isNull():
            return
        self.setPixmap(
            self._source.scaled(
                self.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        )
