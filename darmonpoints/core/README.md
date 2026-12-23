# darmonpoints.core (L0)

No module here imports a higher layer; no module-level mutable state.

| module | contract |
|---|---|
| `errors` | `StoredGroupMismatch(ValueError)`, `MagmaForbiddenError(RuntimeError)` (the classes `groups.store` exports; printed name kept as `darmonpoints.groups.store.*`), `PrecisionError` (subclass of Sage's), `Timeout(RuntimeError)`, `FieldMismatchError(ValueError)` (WP 1b1; raised by `padic.field_model.check_same_field`), `WordCheckError(AssertionError)`, `InconsistentElementError(RuntimeError)`, `MissingRepresentationError(AssertionError)` (WP 2a1; `groups.relations.check_word`, `groups.element`), `MatrixGroupError(AssertionError)`, `WordProblemError(AssertionError)` (WP 2a3; `groups.matrix`). |
| `config` | `Settings`: frozen dataclass, built by `Settings.load(config_file, env, command, **overrides)` and passed around. Precedence: defaults < file (only if given; never read from the CWD) < environment < overrides. File values are literals (`literal_eval`); unknown keys raise. Later WPs add a section as a new field with a default. |
| `logging` | `Log(verbosity, progress, stream)` owns muting and progress; `ProgressBar`; `fwrite`. |
| `precision` | `guard_digits`, `cocycle_loss` (ceil log_p n), `integration_loss` (floor log_p n), `Certified`. |
| `records` | Tagged-value JSON of the result files (`Encoder`, `Decoder`, `dumps`, `load_document`), store codecs, `read_json`, `write_json_once`. Both formats are frozen. |
| `provenance` | `checkout`, `git_commit` (reads `.git`, no binary needed), `code_version`, `CodeSnapshot`, `versions`, `make_header`, `read_header`. Nothing is cached: unlike lc `provenance` (cached per process), a long job takes a `CodeSnapshot` at start and passes it on. |

## Certified precision
`Certified(x, N)` states that the exact value X satisfies v(X - x) >= N, in units of the uniformizer of the parent.
Each operation returns the minimum of the bound propagated from the operands and Sage's tracked precision of the
representative:
`+ -`: min(A, B). `*`: min(v(a)+B, v(b)+A, A+B) (v = precision when the value vanishes). `1/a`: A - 2v(a), needs
v(a) < A. `log` (log p = 0): min_k p^k r - ek with r = A - v(a). `exp`: A, needs v(a), A > e/(p-1).
Exact operands (integers, rationals, exact zero) carry no error; raw p-adic operands (including inexact zeros) are
trusted to their `precision_absolute()`; an exact zero is certified only to the precision cap of its field (in a capped-relative field a product of
elements of positive valuation may correctly be certified beyond the cap). The guarantee is relative
to the certificates of the inputs: wrapping a p-adic element trusts its `precision_absolute()`.

## Configuration inventory
| old input | old reader | decision / Settings field |
|---|---|---|
| env `DARMONPOINTS_NUM_THREADS` | moments.pyx | keep: `threads` |
| env `DARMONPOINTS_FORBID_MAGMA` | groups/store.py | keep: `forbid_magma` |
| env `DARMONPOINTS_FAST_PAIRING_MIN_PREC` | integrals.py | env dropped; `precision.fast_pairing_min_prec` (150) |
| env `DARMONPOINTS_PAIRING_MERGE`, `_EDGES` | integrals.py | dropped (legacy switches, D14) |
| env `DVK_NCPUS` | lc dvk_wrappers | keep: `runtime.ncpus` |
| env `DVK_PARI_STACK_GB` | lc recognition/lindep | keep: `runtime.pari_stack_gb` |
| env `DVK_READ_FROM` | lc data_management | keep: `paths.read_from` |
| env `DVK_RECOGNITION` | lc recognition | env dropped; `recognition_method` ("new") |
| env `DVK_LINDEP_GENERATORS` | lc recognition/lindep | env dropped; `methods.lindep_generators` ("expanded") |
| `outfile` | General | `paths.outfile` |
| `use_ps_dists`, `use_shapiro`, `parallelize`, `up_method`, `sign_at_infinity` | General | `methods.*` |
| `progress_bar` | General | `runtime.progress_bar` |
| `use_sage_db`, `magma_seed`, `use_magma`, `page_path` | General / kwargs | dropped (Sage database, Magma) |
| `idx_orientation`, `idx_embedding`, `algorithm`, `quaternionic`, `cohomological` | DarmonPoint | `point.*` |
| `grouptype`, `hecke_bound`, `timeout`, `check_conductor` | FindCurve, GuessEquation | `curves.*` (per-command values via `command=`) |

Settings validates `recognition_method`, `up_method`, `sign_at_infinity` and `lindep_generators`. `use_ps_dists`
defaults to None ("only if needed", the value of the shipped `config.ini`); the old readers fall back to False
when there is no `config.ini`, so a Stage 5 caller wanting that must pass it.

Test-harness variables (`GOLDEN_*`, `COMPAT_REQUIRE_LC`, `DPU_*`, `BUILD_PYTHONPATH`, `RESULTS_DIR`, `DATASETS`,
`DARMON_DATASETS`) are not settings.
