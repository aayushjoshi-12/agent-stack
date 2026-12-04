"""The TUI's colour themes.

Colours are named by role (Textual's theme variables), never referenced as literals in
the stylesheet, so any registered theme (including the terminal-native ``ansi-*`` ones)
restyles the whole app. These two are true-colour and tuned for contrast, and depth comes
from three background layers (background < surface < panel) instead of borders.
"""

from __future__ import annotations

from textual.theme import Theme

__all__ = ["CARBONFOX", "CHOICES", "DARK", "DEFAULT_THEME", "LIGHT", "THEMES"]

DEFAULT_THEME = "agent-stack-dark"

DARK = Theme(
    name="agent-stack-dark",
    primary="#7c9cff",
    secondary="#b08cff",
    accent="#4fd1c5",
    success="#7bd88f",
    warning="#f2c26b",
    error="#ff7a85",
    foreground="#d8dee9",
    background="#0f1218",
    surface="#151a22",
    panel="#1c232d",
    dark=True,
    variables={
        "footer-key-foreground": "#7c9cff",
        "footer-description-foreground": "#8892a0",
        "footer-background": "#151a22",
        "scrollbar": "#2a3340",
        "scrollbar-hover": "#3a4656",
        "scrollbar-active": "#7c9cff",
        "scrollbar-background": "#0f1218",
    },
)

LIGHT = Theme(
    name="agent-stack-light",
    primary="#2f49c4",
    secondary="#6a3fe0",
    accent="#0a766e",
    success="#1d7a35",
    warning="#9a6200",
    error="#c2255c",
    foreground="#1b2030",
    background="#fbfbfd",
    surface="#eaedf3",
    panel="#d9dee9",
    dark=False,
    variables={
        "foreground-muted": "#4a5266",
        "footer-key-foreground": "#2f49c4",
        "footer-description-foreground": "#3f475a",
        "footer-background": "#eaedf3",
        "scrollbar": "#c3cad8",
        "scrollbar-hover": "#a9b2c4",
        "scrollbar-active": "#2f49c4",
        "scrollbar-background": "#fbfbfd",
    },
)

#: Nightfox's Carbonfox (github.com/EdenEast/nightfox.nvim), mapped onto Textual's roles.
CARBONFOX = Theme(
    name="carbonfox",
    primary="#78a9ff",
    secondary="#be95ff",
    accent="#33b1ff",
    success="#25be6a",
    warning="#08bdba",
    error="#ee5396",
    foreground="#f2f4f8",
    background="#161616",
    surface="#202020",
    panel="#2a2a2a",
    dark=True,
    variables={
        "foreground-muted": "#9b9ea4",
        "footer-key-foreground": "#78a9ff",
        "footer-description-foreground": "#9b9ea4",
        "footer-background": "#202020",
        "scrollbar": "#353535",
        "scrollbar-hover": "#484848",
        "scrollbar-active": "#78a9ff",
        "scrollbar-background": "#161616",
    },
)

THEMES: tuple[Theme, ...] = (DARK, LIGHT, CARBONFOX)

#: What the theme picker offers, in order: (Textual theme name, label). Catppuccin and the
#: terminal's own colours (``ansi-*``: your terminal's palette and background) ship with Textual.
CHOICES: tuple[tuple[str, str], ...] = (
    (DARK.name, "agent-stack dark (default)"),
    (LIGHT.name, "agent-stack light"),
    ("catppuccin-mocha", "Catppuccin Mocha"),
    ("catppuccin-latte", "Catppuccin Latte"),
    (CARBONFOX.name, "Carbonfox"),
    ("ansi-dark", "Terminal colours (dark)"),
    ("ansi-light", "Terminal colours (light)"),
)
