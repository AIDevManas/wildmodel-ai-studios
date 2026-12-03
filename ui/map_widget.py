"""Interactive Web Mercator map widget backed by free OpenStreetMap tiles."""

from __future__ import annotations

import math
from collections import OrderedDict
from pathlib import Path

from PySide6.QtCore import QPointF, QRectF, QStandardPaths, Qt, QUrl, Signal
from PySide6.QtGui import (
    QColor,
    QFont,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QPolygonF,
)
from PySide6.QtNetwork import QNetworkAccessManager, QNetworkReply, QNetworkRequest
from PySide6.QtWidgets import QSizePolicy, QWidget

from map_service import (
    MAJOR_LAKES_POLYGONS,
    MAX_ZOOM,
    MIN_ZOOM,
    TILE_SIZE,
    USER_AGENT,
    WORLD_LAND_POLYGONS,
    bbox_dimensions_km,
    clamp_lat,
    fit_bbox_view,
    lat_lon_to_world_px,
    nice_scale_bar,
    normalize_bbox,
    tile_attribution,
    tile_url,
    world_px_to_lat_lon,
    wrap_lon,
)
from ui.theme import PALETTE
from ui.widgets import _font


def _rgba(hex_color: str, alpha: int) -> QColor:
    color = QColor(hex_color)
    color.setAlpha(alpha)
    return color


def _mono_font(size: int) -> QFont:
    font = QFont("DejaVu Sans Mono")
    font.setPointSize(size)
    return font


def _default_tile_cache_dir() -> Path:
    base = QStandardPaths.writableLocation(QStandardPaths.CacheLocation)
    if base:
        return Path(base) / "tiles"
    return Path.home() / ".cache" / "wildmodel_ai_studios" / "tiles"


class InteractiveMapWidget(QWidget):
    """Slippy map canvas with free OSM/CARTO/Topo tiles and bbox selection."""

    bboxSelected = Signal(float, float, float, float)
    viewChanged = Signal(float, float, int)

    MAX_MEMORY_TILES = 160
    HANDLE_RADIUS = 8.0

    def __init__(
        self,
        cache_dir: Path | None = None,
        fetch_tiles: bool = True,
        parent=None,
    ):
        super().__init__(parent)
        self.setMinimumHeight(140)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setAccessibleName("Interactive region map")

        self._cache_dir = Path(cache_dir) if cache_dir is not None else _default_tile_cache_dir()
        self._fetch_tiles = fetch_tiles
        self._provider = "osm"
        self._zoom = 7
        self._center_lat = -1.95
        self._center_lon = 34.75
        self._bbox: tuple[float, float, float, float] | None = None
        self._region_label = ""
        self._draw_mode = False

        self._panning = False
        self._pan_start = QPointF()
        self._pan_origin_world = QPointF()
        self._drawing = False
        self._draw_anchor: tuple[float, float] | None = None
        self._active_handle: int | None = None
        self._hover_geo: tuple[float, float] | None = None
        self._auto_fit = False

        self._tiles: OrderedDict[tuple[str, int, int, int], QPixmap] = OrderedDict()
        self._failed_tiles: set[tuple[str, int, int, int]] = set()
        self._inflight: dict[tuple[str, int, int, int], QNetworkReply] = {}
        self._nam: QNetworkAccessManager | None = None
        if self._fetch_tiles:
            self._nam = QNetworkAccessManager(self)
            self._nam.finished.connect(self._on_tile_finished)

    # ------------------------------------------------------------ public api
    def provider(self) -> str:
        return self._provider

    def set_provider(self, provider: str) -> None:
        if provider == self._provider:
            return
        self._provider = provider
        self.update()

    def draw_mode(self) -> bool:
        return self._draw_mode

    def set_draw_mode(self, enabled: bool) -> None:
        self._draw_mode = bool(enabled)
        self.setCursor(Qt.CrossCursor if self._draw_mode else Qt.OpenHandCursor)
        self.update()

    def zoom(self) -> int:
        return self._zoom

    def center(self) -> tuple[float, float]:
        return (self._center_lat, self._center_lon)

    def set_center(self, lat: float, lon: float, zoom: int | None = None) -> None:
        self._auto_fit = False
        self._center_lat = clamp_lat(lat)
        self._center_lon = wrap_lon(lon)
        if zoom is not None:
            self._zoom = max(MIN_ZOOM, min(MAX_ZOOM, int(zoom)))
        self.viewChanged.emit(self._center_lat, self._center_lon, self._zoom)
        self.update()

    def zoom_in(self) -> None:
        self.set_center(self._center_lat, self._center_lon, self._zoom + 1)

    def zoom_out(self) -> None:
        self.set_center(self._center_lat, self._center_lon, self._zoom - 1)

    def bbox(self) -> tuple[float, float, float, float] | None:
        return self._bbox

    def set_bbox(
        self,
        bbox: tuple[float, float, float, float] | None,
        label: str = "",
        fit: bool = True,
    ) -> None:
        self._bbox = normalize_bbox(bbox) if bbox is not None else None
        self._region_label = label.strip()
        if fit and self._bbox is not None:
            self.fit_bbox()
            return
        self.update()

    def fit_bbox(self) -> None:
        if self._bbox is None:
            return
        w = max(320, self.width())
        h = max(180, self.height())
        lat, lon, z = fit_bbox_view(self._bbox, w, h, padding=0.26)
        self.set_center(lat, lon, z)
        self._auto_fit = True

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self._auto_fit and self._bbox is not None:
            w = max(320, self.width())
            h = max(140, self.height())
            lat, lon, z = fit_bbox_view(self._bbox, w, h, padding=0.26)
            self._center_lat = lat
            self._center_lon = lon
            self._zoom = z

    # ----------------------------------------------------------- coordinates
    def _world_origin(self) -> QPointF:
        cx, cy = lat_lon_to_world_px(self._center_lat, self._center_lon, self._zoom)
        return QPointF(cx - self.width() / 2.0, cy - self.height() / 2.0)

    def _geo_to_screen(self, lat: float, lon: float) -> QPointF:
        wx, wy = lat_lon_to_world_px(lat, lon, self._zoom)
        origin = self._world_origin()
        return QPointF(wx - origin.x(), wy - origin.y())

    def _screen_to_geo(self, point: QPointF) -> tuple[float, float]:
        origin = self._world_origin()
        return world_px_to_lat_lon(origin.x() + point.x(), origin.y() + point.y(), self._zoom)

    def _bbox_screen_rect(self) -> QRectF | None:
        if self._bbox is None:
            return None
        south, west, north, east = self._bbox
        tl = self._geo_to_screen(north, west)
        br = self._geo_to_screen(south, east)
        return QRectF(tl, br).normalized()

    def _bbox_handles(self) -> list[QPointF]:
        rect = self._bbox_screen_rect()
        if rect is None:
            return []
        return [rect.topLeft(), rect.topRight(), rect.bottomRight(), rect.bottomLeft()]

    def _hit_handle(self, pos: QPointF) -> int | None:
        for index, handle in enumerate(self._bbox_handles()):
            if (pos - handle).manhattanLength() <= self.HANDLE_RADIUS + 4:
                return index
        return None

    # ------------------------------------------------------------ tile cache
    def _tile_path(self, key: tuple[str, int, int, int]) -> Path:
        provider, z, x, y = key
        return self._cache_dir / provider / str(z) / str(x) / f"{y}.png"

    def _remember_tile(self, key: tuple[str, int, int, int], pixmap: QPixmap) -> None:
        self._tiles[key] = pixmap
        self._tiles.move_to_end(key)
        while len(self._tiles) > self.MAX_MEMORY_TILES:
            self._tiles.popitem(last=False)

    def _request_tile(self, provider: str, z: int, x: int, y: int) -> QPixmap | None:
        key = (provider, z, x, y)
        cached = self._tiles.get(key)
        if cached is not None:
            self._tiles.move_to_end(key)
            return cached

        disk_path = self._tile_path(key)
        if disk_path.exists():
            pixmap = QPixmap(str(disk_path))
            if not pixmap.isNull():
                self._remember_tile(key, pixmap)
                return pixmap

        if (
            not self._fetch_tiles
            or self._nam is None
            or key in self._failed_tiles
            or key in self._inflight
        ):
            return None

        request = QNetworkRequest(QUrl(tile_url(provider, z, x, y)))
        request.setRawHeader(b"User-Agent", USER_AGENT.encode("utf-8"))
        request.setTransferTimeout(6000)
        reply = self._nam.get(request)
        reply.setProperty("tile_key", key)
        self._inflight[key] = reply
        return None

    def _on_tile_finished(self, reply: QNetworkReply) -> None:
        key = reply.property("tile_key")
        if key in self._inflight:
            self._inflight.pop(key, None)
        try:
            if reply.error() != QNetworkReply.NoError:
                if key is not None:
                    self._failed_tiles.add(key)
                return
            data = bytes(reply.readAll())
            pixmap = QPixmap()
            if pixmap.loadFromData(data) and not pixmap.isNull() and key is not None:
                self._remember_tile(key, pixmap)
                try:
                    path = self._tile_path(key)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(data)
                except OSError:
                    pass
                self.update()
            elif key is not None:
                self._failed_tiles.add(key)
        finally:
            reply.deleteLater()

    # ------------------------------------------------------------- painting
    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        painter.setRenderHint(QPainter.SmoothPixmapTransform, True)

        outer = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        clip = QPainterPath()
        clip.addRoundedRect(outer, 10, 10)
        painter.setClipPath(clip)

        # Deep obsidian ocean base
        painter.fillRect(self.rect(), QColor(PALETTE["bg_bottom"]))
        self._draw_vector_basemap(painter)
        self._draw_tiles(painter)
        if self._bbox is not None:
            self._draw_bbox_overlay(painter)
        self._draw_hud(painter)

        painter.setClipping(False)
        border_color = _rgba(PALETTE["accent"], 120) if self.hasFocus() else _rgba("#FFFFFF", 28)
        painter.setPen(QPen(border_color, 1.2))
        painter.setBrush(Qt.NoBrush)
        painter.drawRoundedRect(outer, 10, 10)

    def _draw_vector_basemap(self, painter: QPainter) -> None:
        """Draw stylized continents, lakes, and lat/lon graticule under tiles."""
        w = max(1, self.width())
        h = max(1, self.height())
        origin = self._world_origin()
        scale = TILE_SIZE * (2**self._zoom)

        # Subtle lat/lon graticule
        step_deg = 30 if self._zoom <= 3 else (10 if self._zoom <= 6 else (2 if self._zoom <= 9 else 0.5))
        min_lat, min_lon = world_px_to_lat_lon(origin.x(), origin.y() + h, self._zoom)
        max_lat, max_lon = world_px_to_lat_lon(origin.x() + w, origin.y(), self._zoom)

        grid_pen = QPen(_rgba("#FFFFFF", 22), 1)
        painter.setPen(grid_pen)
        lon = math.floor(min_lon / step_deg) * step_deg
        while lon <= max_lon + step_deg:
            sx = self._geo_to_screen(0.0, lon).x()
            if -4 <= sx <= w + 4:
                painter.drawLine(QPointF(sx, 0), QPointF(sx, h))
            lon += step_deg
        lat = math.floor(min_lat / step_deg) * step_deg
        while lat <= max_lat + step_deg:
            if -85.0 <= lat <= 85.0:
                sy = self._geo_to_screen(lat, 0.0).y()
                if -4 <= sy <= h + 4:
                    painter.drawLine(QPointF(0, sy), QPointF(w, sy))
            lat += step_deg

        # Equator subtle accent hairline
        eq_y = self._geo_to_screen(0.0, 0.0).y()
        if 0 <= eq_y <= h:
            painter.setPen(QPen(_rgba(PALETTE["accent"], 42), 1, Qt.DashLine))
            painter.drawLine(QPointF(0, eq_y), QPointF(w, eq_y))

        # Landmasses
        land_fill = QColor("#112820")
        land_stroke = QPen(_rgba(PALETTE["accent"], 75), 1.1)
        painter.setBrush(land_fill)
        painter.setPen(land_stroke)
        for ring in WORLD_LAND_POLYGONS:
            poly = QPolygonF()
            for p_lon, p_lat in ring:
                wx, wy = lat_lon_to_world_px(p_lat, p_lon, self._zoom)
                poly.append(QPointF(wx - origin.x(), wy - origin.y()))
            if not poly.isEmpty():
                painter.drawPolygon(poly)

        # Major lakes (e.g. Lake Victoria right beside Serengeti)
        painter.setBrush(QColor(PALETTE["bg_bottom"]))
        painter.setPen(QPen(_rgba(PALETTE["accent"], 65), 1.0))
        for lake in MAJOR_LAKES_POLYGONS:
            poly = QPolygonF()
            for p_lon, p_lat in lake:
                wx, wy = lat_lon_to_world_px(p_lat, p_lon, self._zoom)
                poly.append(QPointF(wx - origin.x(), wy - origin.y()))
            if not poly.isEmpty():
                painter.drawPolygon(poly)

        # Keep Mercator scale reference in frame
        _ = scale

    def _draw_tiles(self, painter: QPainter) -> None:
        origin = self._world_origin()
        w = self.width()
        h = self.height()
        n_tiles = 2**self._zoom

        tx_min = int(math.floor(origin.x() / TILE_SIZE))
        tx_max = int(math.floor((origin.x() + w) / TILE_SIZE))
        ty_min = max(0, int(math.floor(origin.y() / TILE_SIZE)))
        ty_max = min(n_tiles - 1, int(math.floor((origin.y() + h) / TILE_SIZE)))

        for ty in range(ty_min, ty_max + 1):
            for tx in range(tx_min, tx_max + 1):
                wrapped_x = tx % n_tiles
                pixmap = self._request_tile(self._provider, self._zoom, wrapped_x, ty)
                if pixmap is None:
                    continue
                sx = tx * TILE_SIZE - origin.x()
                sy = ty * TILE_SIZE - origin.y()
                painter.drawPixmap(QRectF(sx, sy, TILE_SIZE, TILE_SIZE), pixmap, QRectF(pixmap.rect()))

    def _draw_bbox_overlay(self, painter: QPainter) -> None:
        rect = self._bbox_screen_rect()
        if rect is None or self._bbox is None:
            return
        display_rect = rect
        if display_rect.width() < 8 or display_rect.height() < 8:
            c = display_rect.center()
            display_rect = QRectF(c.x() - 6, c.y() - 6, 12, 12)

        painter.setBrush(_rgba(PALETTE["accent"], 34))
        painter.setPen(QPen(_rgba(PALETTE["bg_bottom"], 190), 3.4))
        painter.drawRoundedRect(display_rect, 4, 4)
        painter.setBrush(Qt.NoBrush)
        painter.setPen(QPen(QColor(PALETTE["accent"]), 2.0))
        painter.drawRoundedRect(display_rect, 4, 4)

        # Center crosshair + coordinate dot
        center = display_rect.center()
        painter.setPen(QPen(_rgba(PALETTE["accent"], 90), 1.0, Qt.DashLine))
        painter.drawLine(QPointF(center.x() - 10, center.y()), QPointF(center.x() + 10, center.y()))
        painter.drawLine(QPointF(center.x(), center.y() - 10), QPointF(center.x(), center.y() + 10))
        painter.setBrush(QColor(PALETTE["accent"]))
        painter.setPen(QPen(QColor(PALETTE["bg_bottom"]), 1.5))
        painter.drawEllipse(center, 4, 4)

        # Draggable corner handles
        for handle in (
            display_rect.topLeft(),
            display_rect.topRight(),
            display_rect.bottomRight(),
            display_rect.bottomLeft(),
        ):
            painter.setBrush(QColor(PALETTE["accent"]))
            painter.setPen(QPen(QColor(PALETTE["bg_bottom"]), 1.5))
            painter.drawEllipse(handle, 4.5, 4.5)

    def _draw_hud(self, painter: QPainter) -> None:
        w = self.width()
        h = self.height()

        # Top-left region / bbox chip with approximate physical dimensions
        if self._draw_mode:
            pill_text = "Click & drag to draw region bounding box"
        elif self._bbox is not None:
            south, west, north, east = self._bbox
            wk, hk = bbox_dimensions_km(self._bbox)
            size_str = f"{wk:.0f} × {hk:.0f} km" if wk >= 2 and hk >= 2 else f"{wk:.1f} × {hk:.1f} km"
            prefix = f"{self._region_label} · " if self._region_label else ""
            pill_text = f"{prefix}{size_str} · ({south:.2f}, {west:.2f} → {north:.2f}, {east:.2f})"
        else:
            pill_text = "Drag to pan · Wheel to zoom · Box tool to select region"

        painter.setFont(_font(10, QFont.Medium))
        metrics = painter.fontMetrics()
        max_pill_w = max(120, w - 24)
        elided = metrics.elidedText(pill_text, Qt.ElideRight, max_pill_w - 16)
        pill_w = min(max_pill_w, metrics.horizontalAdvance(elided) + 18)
        pill_rect = QRectF(8, 8, pill_w, 22)
        painter.setBrush(_rgba(PALETTE["bg_bottom"], 212))
        pill_border = _rgba(PALETTE["accent"], 180) if self._draw_mode else _rgba("#FFFFFF", 42)
        painter.setPen(QPen(pill_border, 1))
        painter.drawRoundedRect(pill_rect, 6, 6)
        painter.setPen(QColor(PALETTE["accent"] if self._draw_mode else PALETTE["text"]))
        painter.drawText(pill_rect.adjusted(9, 0, -9, 0), Qt.AlignVCenter | Qt.AlignLeft, elided)

        # Bottom-left scale bar + live hover or center coordinates
        bar_px, bar_label = nice_scale_bar(self._center_lat, self._zoom)
        painter.setFont(_mono_font(9))
        disp_lat, disp_lon = self._hover_geo if self._hover_geo is not None else (self._center_lat, self._center_lon)
        coord_text = f"{bar_label}  ·  {disp_lat:.2f}°, {disp_lon:.2f}° · z{self._zoom}"
        scale_w = bar_px + painter.fontMetrics().horizontalAdvance(coord_text) + 28
        scale_rect = QRectF(8, h - 28, min(w - 16, scale_w), 20)
        painter.setBrush(_rgba(PALETTE["bg_bottom"], 205))
        painter.setPen(Qt.NoPen)
        painter.drawRoundedRect(scale_rect, 5, 5)

        line_y = h - 18
        painter.setPen(QPen(QColor(PALETTE["text"]), 1.6))
        painter.drawLine(QPointF(16, line_y), QPointF(16 + bar_px, line_y))
        painter.drawLine(QPointF(16, line_y - 3), QPointF(16, line_y))
        painter.drawLine(QPointF(16 + bar_px, line_y - 3), QPointF(16 + bar_px, line_y))
        painter.setPen(QColor(PALETTE["muted"]))
        painter.drawText(
            QRectF(24 + bar_px, h - 28, max(20, scale_rect.width() - bar_px - 20), 20),
            Qt.AlignVCenter | Qt.AlignLeft,
            coord_text,
        )

        # Bottom-right free map attribution
        attr = tile_attribution(self._provider)
        attr_w = painter.fontMetrics().horizontalAdvance(attr) + 14
        if w - scale_rect.right() > attr_w + 16:
            attr_rect = QRectF(w - attr_w - 8, h - 28, attr_w, 20)
            painter.setBrush(_rgba(PALETTE["bg_bottom"], 190))
            painter.setPen(Qt.NoPen)
            painter.drawRoundedRect(attr_rect, 5, 5)
            painter.setPen(QColor(PALETTE["muted"]))
            painter.drawText(attr_rect, Qt.AlignCenter, attr)

    # --------------------------------------------------------- interaction
    def mousePressEvent(self, event) -> None:
        if event.button() != Qt.LeftButton:
            super().mousePressEvent(event)
            return
        pos = event.position()

        handle = self._hit_handle(pos)
        if handle is not None and self._bbox is not None:
            self._active_handle = handle
            self.setCursor(Qt.CrossCursor)
            event.accept()
            return

        if self._draw_mode or (event.modifiers() & Qt.ShiftModifier):
            self._drawing = True
            self._draw_anchor = self._screen_to_geo(pos)
            lat, lon = self._draw_anchor
            self._bbox = (lat, lon, lat, lon)
            self._region_label = "Custom box"
            self.setCursor(Qt.CrossCursor)
            self.update()
            event.accept()
            return

        self._panning = True
        self._pan_start = pos
        cx, cy = lat_lon_to_world_px(self._center_lat, self._center_lon, self._zoom)
        self._pan_origin_world = QPointF(cx, cy)
        self.setCursor(Qt.ClosedHandCursor)
        event.accept()

    def mouseMoveEvent(self, event) -> None:
        pos = event.position()
        self._hover_geo = self._screen_to_geo(pos)
        if self._active_handle is not None and self._bbox is not None:
            lat, lon = self._hover_geo
            south, west, north, east = self._bbox
            # Handle order: 0=topLeft(N,W), 1=topRight(N,E), 2=bottomRight(S,E), 3=bottomLeft(S,W)
            if self._active_handle == 0:
                north, west = lat, lon
            elif self._active_handle == 1:
                north, east = lat, lon
            elif self._active_handle == 2:
                south, east = lat, lon
            elif self._active_handle == 3:
                south, west = lat, lon
            self._bbox = normalize_bbox((south, west, north, east))
            self._region_label = "Custom box"
            self.update()
            event.accept()
            return

        if self._drawing and self._draw_anchor is not None:
            lat1, lon1 = self._draw_anchor
            lat2, lon2 = self._hover_geo
            self._bbox = normalize_bbox((lat1, lon1, lat2, lon2))
            self.update()
            event.accept()
            return

        if self._panning:
            self._auto_fit = False
            delta = pos - self._pan_start
            new_world_x = self._pan_origin_world.x() - delta.x()
            new_world_y = self._pan_origin_world.y() - delta.y()
            lat, lon = world_px_to_lat_lon(new_world_x, new_world_y, self._zoom)
            self._center_lat, self._center_lon = lat, lon
            self.update()
            event.accept()
            return

        if self._hit_handle(pos) is not None or self._draw_mode:
            self.setCursor(Qt.CrossCursor)
        else:
            self.setCursor(Qt.OpenHandCursor)
        self.update()
        super().mouseMoveEvent(event)

    def leaveEvent(self, event) -> None:
        self._hover_geo = None
        self.update()
        super().leaveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if event.button() != Qt.LeftButton:
            super().mouseReleaseEvent(event)
            return
        if self._active_handle is not None:
            self._active_handle = None
            self.setCursor(Qt.CrossCursor if self._draw_mode else Qt.OpenHandCursor)
            if self._bbox is not None:
                self.bboxSelected.emit(*self._bbox)
            event.accept()
            return

        if self._drawing:
            self._drawing = False
            self._draw_anchor = None
            if self._bbox is not None:
                south, west, north, east = self._bbox
                if abs(north - south) < 0.005 and abs(east - west) < 0.005:
                    # Single click fallback: select a small 0.2° box around click
                    clat, clon = south, west
                    self._bbox = normalize_bbox((clat - 0.1, clon - 0.1, clat + 0.1, clon + 0.1))
                self.bboxSelected.emit(*self._bbox)
            self.set_draw_mode(False)
            event.accept()
            return

        if self._panning:
            self._panning = False
            self.setCursor(Qt.OpenHandCursor)
            self.viewChanged.emit(self._center_lat, self._center_lon, self._zoom)
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event) -> None:
        if event.button() == Qt.LeftButton:
            lat, lon = self._screen_to_geo(event.position())
            self.set_center(lat, lon, self._zoom + 1)
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def wheelEvent(self, event) -> None:
        delta = event.angleDelta().y()
        if delta == 0:
            return
        step = 1 if delta > 0 else -1
        new_zoom = max(MIN_ZOOM, min(MAX_ZOOM, self._zoom + step))
        if new_zoom == self._zoom:
            return
        self._auto_fit = False
        cursor = event.position()
        target_lat, target_lon = self._screen_to_geo(cursor)
        self._zoom = new_zoom
        target_wx, target_wy = lat_lon_to_world_px(target_lat, target_lon, self._zoom)
        new_center_wx = target_wx - (cursor.x() - self.width() / 2.0)
        new_center_wy = target_wy - (cursor.y() - self.height() / 2.0)
        self._center_lat, self._center_lon = world_px_to_lat_lon(
            new_center_wx, new_center_wy, self._zoom
        )
        self.viewChanged.emit(self._center_lat, self._center_lon, self._zoom)
        self.update()
        event.accept()
