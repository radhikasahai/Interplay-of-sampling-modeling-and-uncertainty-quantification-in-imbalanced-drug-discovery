"""One colour palette for the paper figures, and what each colour stands for.

Every figure draws from PALETTE. Within one figure a colour has one meaning. In Figs 8, S4 and S5 the hue marks the
sampling strategy: ORIG blues, SMOTE pinks/reds, UNDER yellow/orange, and the balanced random forests
(ORIG BRF / BRF-W) grays.
"""

PALETTE = {
    'sky': '#4FC3F7', 'blue': '#2F6FD0', 'royal': '#1A32C4', 'ink': '#14213D',
    'teal': '#009688', 'purple': '#7B4FD0', 'lavender': '#B7A6EC',
    'pink': '#FF70C0', 'raspberry': '#D6336C', 'red': '#D50032',
    'gold': '#FFC400', 'amber': '#ED9B40', 'tangerine': '#F4620A',
    'light_gray': '#B4B4B4', 'gray': '#6B6B6B', 'dark_gray': '#3C3C3C',
}
P = PALETTE

# Fig 4: colour = sampling strategy (balanced random forests apart, in gray), shape = model family. The second variant
# of a family (RF-W, GP-RBF, BRF-W) is drawn as an open marker.
KFOLD_COLORS = {'ORIG': P['blue'], 'SMOTE': P['raspberry'], 'UNDER': P['amber'], 'ORIG BRF': P['gray']}
KFOLD_MARKERS = {'RF': 's', 'GP': 'o', 'BRF': '^'}
KFOLD_OPEN = ['RF-W', 'GP-RBF', 'BRF-W']

# Fig 8, S4, S5: a clearly different shade for each of the nine final models.
MODEL_COLORS = {
    'ORIG RF': P['sky'], 'ORIG RF-W': P['teal'], 'ORIG GP-M': P['royal'],
    'SMOTE RF': P['pink'], 'SMOTE GP-M': P['red'],
    'UNDER RF': P['gold'], 'UNDER GP-M': P['tangerine'],
    'ORIG BRF': P['light_gray'], 'ORIG BRF-W': P['dark_gray'],
}

# Legend order of the nine final models: UNDER sits above ORIG BRF / BRF-W.
MODEL_ORDER = ['ORIG RF', 'ORIG RF-W', 'ORIG GP-M', 'SMOTE RF', 'SMOTE GP-M',
               'UNDER RF', 'UNDER GP-M', 'ORIG BRF', 'ORIG BRF-W']

# Fig 3 and S1: train-train, holdout-train, external-train.
SET_COLORS = [P['purple'], P['teal'], P['raspberry']]

# Fig 5: recall, specificity, balanced accuracy, ROC-AUC, precision.
METRIC_COLORS = [P['blue'], P['teal'], P['raspberry'], P['amber'], P['purple']]

# Fig 6: prediction outcome. FP is the consistent-false-positive colour of Fig 7.
OUTCOME_COLORS = {'TP': P['ink'], 'TN': P['lavender'], 'FP': P['amber'], 'FN': P['red']}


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
