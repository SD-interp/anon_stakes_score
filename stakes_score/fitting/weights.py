"""Row weights shared by every stage."""
import numpy as np


def register_weights(rows, multiplicity=None):
    """Equal total weight per register, split equally among its templates, then their rows.

    `rows` needs `register` and `template` columns; the weights sum to one. `multiplicity`, if
    given, counts row i as multiplicity[i] copies of itself, as in a bootstrap resample: rows
    with multiplicity 0 get weight 0, and templates or registers left without rows drop out.
    """
    count = np.ones(len(rows)) if multiplicity is None else np.asarray(multiplicity, np.float64)
    present = count > 0
    mass = rows.groupby('template')['template'].transform('size').to_numpy(np.float64)
    if multiplicity is not None:
        mass = rows.assign(count=count).groupby('template')['count'].transform('sum').to_numpy()
    kept = rows.loc[present]
    templates = rows['register'].map(kept.groupby('register')['template'].nunique())
    denominator = templates.to_numpy(np.float64) * mass * kept['register'].nunique()
    return np.divide(count, denominator, out=np.zeros(len(rows)), where=present)
