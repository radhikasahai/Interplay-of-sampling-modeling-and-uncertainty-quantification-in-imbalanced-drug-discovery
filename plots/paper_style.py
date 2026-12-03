"""One colour palette for the paper figures, and what each colour stands for.

A thing keeps its colour between figures. Hue marks the sampling strategy: ORIG blue, SMOTE red, UNDER orange, and the
balanced random forests (ORIG BRF / BRF-W) gray. Within a strategy RF takes the dark shade and GP the light one. The
class-weighted variants share the colour of RF / BRF and are told apart by a dashed line (Fig 8) or an open marker (Fig 4).
"""

PALETTE = {
    'blue': '#2166AC', 'light_blue': '#9ECAE1', 'red': '#B2182B', 'pink': '#F08A96',
    'dark_orange': '#D9730D', 'gold': '#F6CB52', 'amber': '#ED9B40', 'gray': '#6B6B6B', 'light_gray': '#BDBDBD',
    'chance_gray': '#D9D9D9', 'teal': '#35978F', 'purple': '#7B62A3',
}
P = PALETTE

# Fig 4, 8, S4, S5: one colour per configuration (GP-RBF, drawn only in Fig 4, shares the GP-M colour).
MODEL_COLORS = {
    'ORIG RF': P['blue'], 'ORIG RF-W': P['blue'], 'ORIG GP-M': P['light_blue'], 'ORIG GP-RBF': P['light_blue'],
    'SMOTE RF': P['red'], 'SMOTE GP-M': P['pink'], 'SMOTE GP-RBF': P['pink'],
    'UNDER RF': P['dark_orange'], 'UNDER GP-M': P['gold'], 'UNDER GP-RBF': P['gold'],
    'ORIG BRF': P['gray'], 'ORIG BRF-W': P['gray'],
}

# Fig 4: shape = model family; the second variant of a family (RF-W, GP-RBF, BRF-W) is drawn as an open marker.
KFOLD_MARKERS = {'RF': 's', 'GP': 'o', 'BRF': '^'}
KFOLD_OPEN = ['RF-W', 'GP-RBF', 'BRF-W']

# Fig 8, S4, S5: line style (the class-weighted variants are dashed).
MODEL_LINESTYLES = {m: '--' if m.endswith('-W') else '-' for m in MODEL_COLORS}

# Legend order of the nine final models: UNDER sits above ORIG BRF / BRF-W.
MODEL_ORDER = ['ORIG RF', 'ORIG RF-W', 'ORIG GP-M', 'SMOTE RF', 'SMOTE GP-M',
               'UNDER RF', 'UNDER GP-M', 'ORIG BRF', 'ORIG BRF-W']

# Fig 8, S4, S5: the chance diagonal, drawn underneath the curves.
CHANCE_LINE = dict(color=P['chance_gray'], linestyle='-', linewidth=1, zorder=0)

# Fig 3 and S1: train-train, holdout-train, external-train.
SET_COLORS = [P['purple'], P['teal'], P['red']]

# Fig 2: one colour per dataset (rows of the overlap plot); the external set keeps the external colour of Fig 3.
DATASET_COLORS = {
    'NEK2 binding': P['blue'], 'NEK3 binding': P['teal'], 'NEK5 binding': P['gold'], 'NEK9 binding': P['purple'],
    'NEK2 inhibition': P['light_blue'], 'NEK9 inhibition': P['dark_orange'], 'external': P['red'],
}

# Fig 5: recall, specificity, precision, balanced accuracy, ROC-AUC (each metric keeps its colour).
METRIC_COLORS = [P['blue'], P['teal'], P['purple'], P['red'], P['amber']]

# Fig 6: prediction outcome. FP is the consistent-false-positive colour of Fig 7.
OUTCOME_COLORS = {'TP': P['blue'], 'TN': P['light_gray'], 'FP': P['amber'], 'FN': P['red']}

# Fig 7 panel B (panel A keeps its own Butina cluster colours).
FIG7_CLASS_COLORS = {'fp': P['amber'], 'train_active': P['red'], 'train_inactive': P['pink'], 'ext_other': '#FFFFFF'}


def snug(fig, gap=0.04):
    """Pull the figure title, shared axis labels and figure legends up against the panels (gap in inches).

    Call after the layout is final, just before savefig. The layout engine is switched off so nothing moves back.
    """
    from matplotlib.transforms import Bbox

    fig.canvas.draw()
    fig.set_layout_engine('none')
    renderer = fig.canvas.get_renderer()
    dpi, (W, H) = fig.dpi, fig.get_size_inches()

    def inches(artist_bbox):
        return Bbox(artist_bbox.get_points() / dpi)

    panels = Bbox.union([inches(ax.get_tightbbox(renderer)) for ax in fig.axes if ax.get_visible()])
    x0, y0, x1, y1 = panels.extents
    mid_x, mid_y = (x0 + x1) / 2, (y0 + y1) / 2

    if fig._suptitle is not None and fig._suptitle.get_text():
        fig._suptitle.set(position=(mid_x / W, (y1 + gap) / H), va='bottom', ha='center')
    bottom, left = y0, x0
    if fig._supylabel is not None:
        fig._supylabel.set(position=((x0 - gap) / W, mid_y / H), ha='right', va='center')
    if fig._supxlabel is not None:
        fig._supxlabel.set(position=(mid_x / W, (y0 - gap) / H), va='top', ha='center')
        bottom = y0 - gap - inches(fig._supxlabel.get_window_extent(renderer)).height

    boxes = [(leg, inches(leg.get_window_extent(renderer))) for leg in fig.legends]
    right = [(leg, b) for leg, b in boxes if b.x0 > mid_x]
    below = [(leg, b) for leg, b in boxes if b.x0 <= mid_x]

    def place(leg, x, y):
        leg._loc = 3  # lower left corner at (x, y)
        leg.borderaxespad = 0
        leg.set_bbox_to_anchor((x / W, y / H), transform=fig.transFigure)

    if right:
        dx = x1 + 2 * gap - min(b.x0 for _, b in right)
        for leg, b in right:
            place(leg, b.x0 + dx, b.y0)
    for leg, b in below:
        bottom -= gap + b.height
        place(leg, mid_x - b.width / 2, bottom)
    for text in fig.texts:  # footnotes under the panels
        if text not in (fig._suptitle, fig._supxlabel, fig._supylabel) and text.get_position()[1] < 0.05:
            bottom -= gap
            text.set(position=(mid_x / W, bottom / H), va='top', ha='center')
            bottom -= inches(text.get_window_extent(renderer)).height
