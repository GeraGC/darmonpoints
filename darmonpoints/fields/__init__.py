r"""
Number fields, binary quadratic forms and class fields (PARI through cypari2 only).

The three modules do not import each other. ``numfield`` takes its ``PrecisionError`` from ``core.errors``;
``qforms`` and ``class_fields`` import nothing from darmonpoints. No p-adic embeddings live here (they belong to
``padic.field_model``).
"""
