"""Opens the rain god's mouth and doorway and cuts seats for the bronze eyes (used by make_skin.py)."""
FACE, MOUTH, EYE, EYEX, EYER = .17, .235, .455, .172, .098
def rbox(x, y, w, h, r): qx, qy = np.abs(x) - w + r, np.abs(y) - h + r; return np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0) - r
def carve(x, y, z, f, h):
    g = y.ravel()[np.argmax((f > .5).any((0, 2)))]; ax = lambda a, b: np.maximum(a - z, z - b)                                    # slab between two depths
    I = lambda d: np.clip(.5 - d / h / 3, 0, 1); cut = lambda f, *d: np.minimum(f, 1 - I(np.maximum.reduce(np.broadcast_arrays(*d)))); add = lambda f, *d: np.maximum(f, I(np.maximum.reduce(np.broadcast_arrays(*d))))
    prof = [round(float(z.ravel()[np.where(f[np.argmin(abs(x.ravel() - a)), np.argmin(abs(y.ravel() - b))] > .5)[0].max(initial=0)]), 3) for a, b in ((.2, .33), (-.2, .33), (0, .1), (.27, .235), (-.27, .235), (EYEX, EYE), (-EYEX, EYE), (.29, EYE), (0, EYE))]; print('ground', round(float(g), 3), 'depths cheek, chin, corners, eyes, temple, bridge', prof)
    f = cut(f, rbox(x, y - MOUTH, .27, .135, .04), ax(FACE - .03, 1)); f = add(f, rbox(x, y - MOUTH, .262, .152, .05), ax(FACE - .12, FACE + .045)); f = cut(f, rbox(x, y - MOUTH, .20, .092, .035), ax(FACE - .42, 1))
    d = np.where(y > g + .285, np.hypot(x, y - g - .285), np.abs(x)) - .145; f = cut(f, d)
    for s in (-1, 1): r = np.hypot(x - s * EYEX, y - EYE); f = add(f, r - EYER - .024, ax(FACE - .10, FACE + .03)); f = cut(f, r - EYER, ax(FACE - .04, 1))
    return f
