"""Common appearance and output of the figures."""
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.colors import LightSource, to_rgb  # noqa: E402
from PIL import Image  # noqa: E402

from common import FIGURES  # noqa: E402

DPI = 600
INK = '#101827'
TEAL, ORANGE, PURPLE, BLUE, RED, SLATE = '#008474', '#E66B00', '#7022C9', '#006BCB', '#B91C38', '#334155'
TERRAIN = '#DCD2B9'


def use_style():
    """Times New Roman where it is installed, otherwise a serif font with the same metrics."""
    installed = {f.name for f in font_manager.fontManager.ttflist}
    family = next((f for f in ('Times New Roman', 'Liberation Serif', 'Nimbus Roman') if f in installed), 'DejaVu Serif')
    plt.rcParams.update({
        'font.family': [family], 'font.serif': [family], 'font.size': 12, 'mathtext.fontset': 'custom',
        'mathtext.rm': family, 'mathtext.it': f'{family}:italic', 'mathtext.bf': f'{family}:bold',
        'text.color': INK, 'axes.labelcolor': INK, 'axes.edgecolor': INK, 'axes.labelweight': 'bold',
        'axes.titleweight': 'bold', 'axes.titlesize': 15, 'axes.linewidth': 1.2, 'axes.spines.top': False,
        'axes.spines.right': False, 'axes.axisbelow': True, 'xtick.color': INK, 'ytick.color': INK,
        'xtick.labelsize': 11, 'ytick.labelsize': 11, 'legend.fontsize': 11, 'legend.frameon': False,
        'figure.facecolor': 'white', 'axes.facecolor': 'white', 'savefig.facecolor': 'white',
        'grid.color': '#BFC8D4', 'grid.linewidth': 0.65})


def save(fig, name):
    """Write the figure as an RGB image with 600 dpi to outputs/figures/."""
    FIGURES.mkdir(parents=True, exist_ok=True)
    path = FIGURES / f'{name}.png'
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    with Image.open(path) as image:
        rgb = image.convert('RGB')
    rgb.save(path, dpi=(DPI, DPI))
    print(path.relative_to(FIGURES.parents[1]))


def shaded_terrain(x, y, z):
    """Hill-shaded RGBA colours of a ground grid; nodes outside the model are transparent."""
    filled = np.where(np.isfinite(z), z, np.nanmin(z))
    shade = np.flipud(LightSource(315, 42).hillshade(np.flipud(filled), dx=x[1] - x[0], dy=y[1] - y[0]))
    rgb = (0.63 + 0.37 * shade[..., None]) * np.array(to_rgb(TERRAIN))
    return np.dstack([rgb, np.isfinite(z).astype(float)])
