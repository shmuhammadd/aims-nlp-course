"""Title-slide picture for the course introduction: text in five African languages, then an image and a speech tile."""
from matplotlib.font_manager import FontProperties

from figstyle import *

ETHIOPIC = FontProperties(fname="/System/Library/Fonts/Supplemental/Kefa.ttc")
WORDS = [("Sannu", "Hausa"), ("Báwo ni", "Yoruba"), ("Habari", "Swahili"), ("ሰላም", "Amharic"), ("Sawubona", "isiZulu")]
COLOURS = [BLUE, VIOLET, NAVY]

fig, ax = new_fig(height=1.9)
fig.set_size_inches(8.0, 1.9)
ax.set_xlim(0, 7.3); ax.set_ylim(0, 1.2); ax.axis("off")


def tile(x, colour, label):
    ax.add_patch(plt.Rectangle((x + 0.04, 0.05), 0.92, 1.1, color=colour))
    ax.text(x + 0.5, 0.25, label, ha="center", va="center", color="white", fontsize=8)


for i, (word, lang) in enumerate(WORDS):
    tile(i, COLOURS[i % 3], lang)
    ax.text(i + 0.5, 0.7, word, ha="center", va="center", color="white", fontsize=10.5, weight="bold",
            fontproperties=ETHIOPIC if lang == "Amharic" else None)

x = 5.3  # a gap, then the other modalities
tile(x, VIOLET, "Image")
ax.add_patch(plt.Rectangle((x + 0.2, 0.45), 0.6, 0.55, fill=False, ec="white", lw=1.5))
ax.add_patch(plt.Polygon([(x + 0.2, 0.45), (x + 0.42, 0.75), (x + 0.55, 0.6), (x + 0.68, 0.8), (x + 0.8, 0.45)], color="white"))
ax.add_patch(plt.Circle((x + 0.35, 0.88), 0.05, color="white"))

x = 6.3
tile(x, BLUE, "Speech")
t = np.linspace(0, 1, 23)
amp = 0.22 * np.abs(np.sin(9 * t)) * np.sin(np.pi * t) + 0.02
ax.vlines(x + 0.15 + 0.7 * t, 0.72 - amp, 0.72 + amp, color="white", lw=1.6)
save(fig, "00_hello")
