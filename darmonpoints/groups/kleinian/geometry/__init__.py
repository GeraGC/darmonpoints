r"""
The 3-dimensional hyperbolic geometry of the Kleinian groups (WP 2b): successor of the geometry half of
``kleinian.py`` (and of ``util.JtoP`` / ``util.act_H3``). Pure Python on ``gmpy2.mpfr``; every public function taking
a :class:`Context` runs in a local gmpy2 context of its precision and leaves the ambient precision unchanged.

Modules: ``context`` (precision), ``quat`` (quaternions, ball matrices, the left action), ``spheres`` (spheres,
circles), ``intervals`` (lists of angle intervals), ``exterior`` (exterior domains), ``volumes`` (Lobachevsky function,
polyhedron volume), ``upper`` (upper half space over Sage's real quaternions).
"""

from .context import Context, with_ctx, with_self_ctx
from .exterior import (
    cut_interval,
    exterior_domain,
    interval_of_circle,
    is_in_exterior_domain,
    update_exterior_domain,
)
from .intervals import intersection_compacts, length_interval, merge_intervals, point_in_interval
from .quat import (
    action,
    colinear,
    mmul,
    point,
    qadd,
    qconj,
    qinv,
    qmul,
    qreal,
    qscal,
    qsub,
    qzero,
    scalar,
    sqrnorm,
    triple,
    vecprod,
    zero_to_p,
)
from .spheres import (
    Circle,
    Sphere,
    angle_in_plane,
    btoh,
    delta_dist,
    end_points,
    intersection_angle,
    is_exterior,
    is_interior,
    perturbated_btoh,
    plane_basis,
    point_in_circle,
    points_to_sphere,
    same_circle,
    same_sphere,
    spheres_intersection,
)
from .upper import act_h3, jtop
from .volumes import compute_zetas, d_volume_ball, lobachevsky, polyhedron_volume, radius_ball, volume_ball
