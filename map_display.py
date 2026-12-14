"""Shared map controls: metric scale bar and slower wheel zoom."""

from __future__ import annotations

import folium
from branca.element import MacroElement
from jinja2 import Template


class MetricScale(MacroElement):
    """Leaflet scale bar, metres only, bottom-left.

    The layer switcher is shifted off the right edge so map screenshots
    show the campus only.
    """

    _template = Template(
        """
        {% macro header(this, kwargs) %}
        <style>
            .leaflet-control-layers {
                transform: translateX(calc(100% + 48px));
            }
        </style>
        {% endmacro %}
        {% macro script(this, kwargs) %}
            L.control.scale({
                position: "bottomleft",
                metric: true,
                imperial: false,
                maxWidth: 160
            }).addTo({{ this._parent.get_name() }});
        {% endmacro %}
        """
    )


def polish_map(m: folium.Map) -> folium.Map:
    """Continuous, slow wheel zoom, plus a metric scale bar.

    zoomSnap 0 keeps a scroll from jumping to the next quarter level.
    A high wheelPxPerZoomLevel means one wheel notch moves the map only
    a fraction of a zoom level.
    """
    m.options["zoomSnap"] = 0
    m.options["zoomDelta"] = 0.15
    m.options["wheelPxPerZoomLevel"] = 1200
    m.options["wheelDebounceTime"] = 10
    m.options["zoomAnimation"] = False
    m.add_child(MetricScale())
    return m
