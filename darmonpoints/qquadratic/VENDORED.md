# Vendored: Q-Quadratic (James Rickards)

Upstream: https://github.com/JamesRickards-Canada/Q-Quadratic
Commit `9bf5b42b10515e7dddc6b1f340409c913bce4d60` (git tree `4471830993c4708d145bd977a595d6a0faec636e`).
License: GPL-3 (see `vendor/LICENSE`).

A C library (`vendor/qq_*.c`, `vendor/qquadraticdecl.h`) with its GP interface (`vendor/qquadratic.gp`,
`vendor/intersectionseries.gp`). `setup.py` builds the library against the PARI of the environment as
`darmonpoints/qquadratic/_libqquadratic.<abi>.so`, without `-march=native` (upstream's Makefile uses it). It is not a
Python module: the GP file loads it with `install()`, through the loader `darmonpoints.qquadratic`.

Not vendored: the PDF guides, `fdviewer.py`, `example.gp`, `sample_fundamentaldomaincalcs.gp`, `.gitattributes`, and
the build scripts `configure`, `Makefile` and their output `qquadratic.cfg` (which holds an absolute path to
`pari.cfg`; `setup.py` replaces them).

`embedding_labels.gp` is not part of Q-Quadratic: it is copied unchanged from level-computations
(`level_computations/embedding_labels.gp`).

## Local changes

One, in `vendor/qquadratic.gp`: the line

    qquad_library = strprintf("./libqquadratic-%d-%d-%d.so", parigp_version[1], parigp_version[2], parigp_version[3]);

(a path relative to the working directory) is replaced by a comment and three statements: `qquad_library` is kept if
already set and otherwise read from the environment variable `DARMONPOINTS_QQUADRATIC_LIB` (set by the loader); an
error if it is not set; an error if the GP session is not of the PARI version the library was built for. In the last case
`qquad_library` is first set to a path that does not exist: GP goes on reading a file after an error, and every
`install()` must then fail, so that no function is defined.

## Patches of the vendored sources (proposals, WP 1e2)

Behavioural defects found by WP 1e2 (`stage1/1e2/REPORT.md`) in upstream 9bf5b42. Each patch is listed in `patches.json`
(`id`, `file`, the exact `old` and `new` text; `tests/qquadratic/test_vendored.py` undoes them and checks the upstream
sha256 below) and has a test `tests/qquadratic/test_defect_*.py` that fails on the unpatched library
(`QQ_TEST_LIB=<library>` runs the tests against another build). They are PROPOSALS: nothing is sent upstream.

- `lat-sign` (`vendor/qq_base.c`): lat_smallvectors with a positive lower bound did not return (mirror about U[1] instead of -U[1]). lat_smallvectors_cholesky mirrored x[1] about U[1] instead of -U[1] when a lower bound C1 > 0 is given: for U[1] > 0 it walked backwards forever.

- `lat-perm` (`vendor/qq_base.c`): lat_smallvectors: wrong vectors in dimension >= 3 (inverse permutation), qa_smallnorm1elts incomplete. lat_smallvectors built Snew with the inverse of the sorting permutation but mapped the solutions back with it as well (and the condition matrix with the other one): wrong vectors in dimension >= 3 for a permutation that is not an involution.

- `sortedembed-guard` (`vendor/qq_quat.c`): qa_sortedembed: clear error instead of a non-terminating loop on D non-fundamental with a level prime dividing D. qa_sortedembed passed a form of discriminant D/g^2 to bqf_isequiv_set, which does not check the discriminant and never terminates on it; raise an error instead (and check the returned index).

## Checksums

`vendored.sha256` lists the files as vendored (`sha256sum -c vendored.sha256` in this directory). Upstream files at
the pinned commit:

    7f6e8a22a471d059c083dc4e6c26aa163a52fb164dbe09276276ed0a39f78529  intersectionseries.gp
    3972dc9744f6499f0f9b2dbf76696f2ae7ad8af9b23dde66d6af86c9dfb36986  LICENSE
    943a42058bdc5a7c99e6f0cade8dc3910fcbd1572b0cb7708e0b090fb5235bd8  qq_base.c
    e5d914fd15fd8e0c863fe25739d511677f6b8212b2d412e35a9725aba0b450e6  qq_bqf.c
    8461ddfbc9458287f47ebdee56011a30b4ed0b14f9df047574546be39c1f76f4  qq_bqf_int.c
    6bf155c4e3b8d04be0bfd54de59882defe1cd21aeb174fc9304ce63c8d9ad498  qq_geometry.c
    406545642d21a09c3d3399779d51b70e1e737d984e6a8f9e3c767bb433ce5641  qq_quat.c
    da29e50a334e3d8dc4ae76fa10ccb5da822b5a04a41d9dc8813f9311367f5823  qq_quat_int.c
    90b75b47a6cb6b8733e1fe4ab740712d7b690ae6fe2e21df699c47cdc78ef461  qquadraticdecl.h
    56fd2a1b604e9a6e66d16705dd102fef525d7f9461ecac8436f33ed48a23b140  qquadratic.gp
    44d5ee9bda75b7a9bdbc91d29e86283fddcc99d10fb67e7f2a2d5e5faa8a23ed  qq_visual.c
    258ff32a7824e3106d10aa70d0aea02eaa4249f02e9e0ffeec6b9272805a0edc  README.md
