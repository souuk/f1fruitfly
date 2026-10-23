"""Shared native-dashboard colors."""

GROUND = (255, 255, 255)
PANEL = (255, 255, 255)
ROAD = (202, 205, 208)
ROAD_EDGE = (119, 125, 130)
INK = (32, 32, 32)
MUTED = (104, 104, 104)
RULE = (215, 215, 215)
BLUE = (0, 111, 166)
BLOSSOM = (218, 103, 150)
SENSOR_LINE = (90, 143, 173)
WARNING = (145, 95, 16)
RED = (184, 55, 69)
TRACE_COLORS = (BLUE, BLOSSOM, (36, 135, 120), (145, 112, 185), (180, 127, 48), (85, 110, 139))
TRACE_TEXT_COLORS = tuple(
    tuple(round(channel * 0.78) for channel in color) for color in TRACE_COLORS
)
