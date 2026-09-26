"""Expression-answer equivalence, for `answer_format: Expression` keys.

Split out of scoring.py because IME, ITA and CMI are *mostly* Expression --
2211 of the stored hard-subset cells -- and the single-`sympy.simplify` check
that lives in scoring._expressions_match was built for the handful of
Expression rows JEE and TMUA contribute (zero, in fact). On the Brazilian and
CMI papers it was calling correct answers wrong at scale.

The failures were never about mathematics. Sampling every distinct
(key, claim) pair the stored runs scored `incorrect`, the answer was right and
the comparator wrong in five recurring ways:

  1. Unicode math.       claim `2π`, `4000π/3`, `±sqrt(2)/2`, `λ^2`
                         vs key `2\\pi`, `\\frac{4000\\pi}{3}`. sympy's parser
                         sees `π` as an unknown one-character symbol, so
                         `2*π - 2*pi` does not simplify to 0.
  2. Multi-value answers. key `b=6+\\sqrt{11}, c=6-\\sqrt{11}` vs claim
                         `Tuple(6+sqrt(11), 6-sqrt(11))`; key
                         `z=-1/2+\\sqrt{3}/2 i \\text{ou} z=-1/2-\\sqrt{3}/2 i`
                         vs claim `-1/2 + I*sqrt(3)/2, -1/2 - I*sqrt(3)/2`.
                         Both sides list the same values; only the packaging
                         and the separator differ. ITA keys separate with the
                         Portuguese "ou", models separate with commas.
  3. Containers.         `Tuple(...)`, `Matrix([[...]])`, `{...}`, `[...]`
                         against `\\begin{pmatrix}...\\end{pmatrix}`,
                         `\\{...\\}`, or a bare comma list.
  4. `\\pm`.              key `\\pm 1` and claim `±sqrt(2)/2` each denote a
                         two-element set, written as one term.
  5. Decoration.         `\\operatorname{tr}(AB)=`, trailing units
                         (`400\\pi\\ \\mathrm{cm}^2`), and a named left-hand
                         side on one side only (`V=\\frac{3a^3}{4}\\sin\\theta`
                         vs `3/4*a**3*sin(theta)`).

So the comparison here is: normalize both sides, decompose each into the set
of values it denotes, then match those sets pairwise under sympy equivalence.

DELIBERATELY NOT DONE -- splitting on a separator that appears *inside* a
value. `_split_top_level` tracks bracket depth precisely so `f(x, y)`,
`\\frac{a, b}{c}` and `Matrix([[1, 2], [3, 4]])` are never torn apart. The
scoring.py docstring's warning against set-of-tokens logic for Expression
still stands and is not what this does: components are compared as whole
expressions by sympy, never as shared token multisets, so
`\\frac{(p^n-1)(p^n-p)}{(p^2-1)(p^2-p)}` and
`\\frac{(p^n-1)(p^{n-1}-1)}{(p^2-1)(p-1)}` remain different -- that pair is a
real model error in the stored CMI runs and must keep scoring wrong.

Order does not matter, COUNT does. A question whose key lists four roots is
answered correctly by those four roots in any order -- no exam in this corpus
keys an ordering -- but the claim must list the same NUMBER of values, so a
model naming two of four roots, or padding a two-value key with four values,
scores wrong. Without that arity check `covered()` alone would accept a claim
that merely contains the key.
"""

from __future__ import annotations

import re

# Unicode math that models emit and the keys write as LaTeX macros. Applied to
# BOTH sides, so this is notation normalization rather than a search for a
# match. Greek letters become their sympy/LaTeX *names* (`π` -> `pi`), which is
# what `\pi` also collapses to, so the two spellings meet in the middle.
_UNICODE_MATH = {
    "\u03c0": "pi", "\u221e": "oo", "\u2212": "-", "\u00d7": "*",
    "\u22c5": "*", "\u00b7": "*", "\u2044": "/", "\u2013": "-", "\u2014": "-",
    "\u2264": "<=", "\u2265": ">=", "\u2260": "!=", "\u2261": "==",
    "\u222a": "|", "\u2229": "&",
    "\u03b1": "alpha", "\u03b2": "beta", "\u03b3": "gamma", "\u03b4": "delta",
    "\u03b5": "epsilon", "\u03b6": "zeta", "\u03b7": "eta", "\u03b8": "theta",
    "\u03bb": "lamda", "\u03bc": "mu", "\u03bd": "nu", "\u03be": "xi",
    "\u03c1": "rho", "\u03c3": "sigma", "\u03c4": "tau", "\u03c6": "phi",
    "\u03c7": "chi", "\u03c8": "psi", "\u03c9": "omega",
    "\u0393": "Gamma", "\u0394": "Delta", "\u0398": "Theta",
    "\u039b": "Lamda", "\u03a3": "Sigma", "\u03a6": "Phi", "\u03a9": "Omega",
    "\u221a": "sqrt", "\u2205": "EmptySet",
}

# sympy spells lambda "lamda" (no b). A key or a claim writing `\lambda` or
# `lambda` must land on the same symbol as one writing `λ`, and `lambda` is a
# Python keyword the parser would choke on regardless.
_GREEK_MACROS = (
    "alpha", "beta", "gamma", "delta", "epsilon", "varepsilon", "zeta", "eta",
    "theta", "vartheta", "iota", "kappa", "mu", "nu", "xi", "omicron",
    "pi", "varpi", "rho", "varrho",
    "sigma", "varsigma", "tau", "upsilon", "phi", "varphi", "chi", "psi",
    "omega", "Gamma", "Delta", "Theta", "Lambda", "Xi", "Pi", "Sigma",
    "Upsilon", "Phi", "Psi", "Omega",
)
# NOTE: lowercase "pi" is load-bearing and was missing in the first cut. Any
# macro not in this list falls through to latex_to_expr's catch-all
# `\[A-Za-z]+ -> " "`, so `2\pi` silently became `2` and compared EQUAL to a
# claim of `2`. The "pi must not be dropped" stub problem exists for that.

# Trailing physical units. These are presentation on an exam answer -- the key
# for ITA 2023's sphere question is `\frac{4000\pi}{3}\ \mathrm{cm}^3` and no
# model writes the unit inside its DSL claim -- so they are stripped from both
# sides rather than parsed. Only ever removed at the END of a component, so a
# variable legitimately named `m` or `s` mid-expression survives.
#
# A REAL separator before the unit is mandatory. Without it this matched a bare
# `s`/`m`/`g` wherever a component happened to end with one, so `\frac{1}{1-s}`
# lost its variable and normalized to `\frac{1}{1-`. By the time this runs
# _strip_decoration has already unwrapped `\mathrm{cm}` into `cm`, and the
# original always carried a `\ ` or `\,` in front of it, so the space survives.
_UNIT_RE = re.compile(
    r"(?:\\[,;!]|\s)+"
    r"(?:cm|mm|km|m|kg|g|s|rad|graus|deg|un|u\.a\.)"
    r"(?![A-Za-z0-9])\s*(?:\^\s*\{?\s*[23]\s*\}?)?\s*$",
    re.IGNORECASE,
)

# Words and macros that separate alternatives in a key. ITA/IME keys are
# Portuguese ("ou"), CMI's are English ("or"). Written as a macro (`\text{ou}`)
# or bare. Matched only as a whole word so the `or` inside `for` survives.
_ALT_WORDS = r"(?:ou|or|e|and)"
_ALT_SEP_RE = re.compile(
    r"(?:\\(?:text|mathrm|operatorname)\s*\{\s*" + _ALT_WORDS + r"\s*\}"
    r"|\b" + _ALT_WORDS + r"\b)",
    re.IGNORECASE,
)

# A named left-hand side: `V=`, `b=`, `f(x)=`, `T_1=`, `\operatorname{tr}(AB)=`.
# Mirrors scoring.strip_assignment_lhs but also accepts an \operatorname or
# \mathrm head, which is how CMI and ITA name a quantity.
_ASSIGN_LHS_RE = re.compile(
    r"^\s*(?:\\(?:operatorname|mathrm|text)\s*\{[^{}]*\}|[A-Za-z][A-Za-z0-9]*)"
    r"(?:\s*_\s*\{?[A-Za-z0-9]*\}?)?(?:\s*\([^()=]*\))?\s*=(?!=)"
)

_SET_WRAPPERS = (
    (r"\{", r"\}"), ("{", "}"), ("[", "]"), ("(", ")"),
)


# \begin{pmatrix}-3 & 1\\-7 & 2\end{pmatrix} and friends. The entries ARE the
# answer; the environment is packaging. Flattened to a comma list so it
# decomposes exactly like the `Matrix([[-3, 1], [-7, 2]])` a model writes.
_MATRIX_ENV_RE = re.compile(
    r"\\begin\s*\{\s*(?:p|b|B|v|V|small)?matrix\s*\}(.*?)\\end\s*\{\s*(?:p|b|B|v|V|small)?matrix\s*\}",
    re.DOTALL,
)

# \sin\theta, \cos{2x}, \log n -- a LaTeX function applied without parentheses.
# Must run BEFORE the Greek macros are renamed, otherwise `\sin\theta` collapses
# to the single symbol `sintheta`.
_LATEX_FUNCS = ("arcsin", "arccos", "arctan", "sinh", "cosh", "tanh",
                "sin", "cos", "tan", "sec", "csc", "cot", "log", "ln", "exp")
_LATEX_FUNC_APPLY_RE = re.compile(
    r"\\(" + "|".join(_LATEX_FUNCS) + r")\b\s*(\\[A-Za-z]+|\{[^{}]*\}|[A-Za-z0-9]+)"
)


def _apply_unicode(s: str) -> str:
    for src, dst in _UNICODE_MATH.items():
        s = s.replace(src, dst)
    return s


def _flatten_matrix_envs(s: str) -> str:
    def repl(m):
        body = m.group(1)
        body = re.sub(r"\\\\", ",", body)   # row break
        body = body.replace("&", ",")        # column break
        return "Matrix(" + body.strip().strip(",") + ")"
    prev = None
    while prev != s:
        prev = s
        s = _MATRIX_ENV_RE.sub(repl, s)
    return s


def _strip_decoration(s: str) -> str:
    """LaTeX packaging that carries no mathematical content."""
    s = _flatten_matrix_envs(s or "")
    for _ in range(3):
        s = re.sub(r"\\boxed\s*\{(.*)\}", r"\1", s, flags=re.DOTALL)
    s = s.replace("$", "").replace("`", "")
    s = re.sub(r"\\(?:left|right|big|Big|bigg|Bigg)\b", "", s)
    s = re.sub(r"\\(?:quad|qquad|,|;|!|\s)", " ", s)
    s = re.sub(r"\\(?:displaystyle|limits)\b", "", s)
    # \text{...}/\mathrm{...} around a whole word is prose decoration, but
    # \operatorname{tr} is a function name -- keep the name, drop the macro.
    s = re.sub(r"\\(?:operatorname|mathrm|mathbf|mathit|text|textrm)\s*\{([^{}]*)\}", r"\1", s)
    s = re.sub(r"\\mathbb\s*\{([^{}]*)\}", r"\1", s)
    return s.strip()


def _strip_units(s: str) -> str:
    prev = None
    while prev != s:
        prev = s
        s = _UNIT_RE.sub("", s).strip()
    return s


def strip_assignment(s: str) -> str:
    """`V=\\frac{3a^3}{4}` -> `\\frac{3a^3}{4}`; `x*y - x = 0` -> unchanged.

    Only a lone name (optionally subscripted or applied) counts as a label. An
    operator on the left means the equation IS the answer -- a locus, a
    constraint, a recurrence -- and must be compared whole.
    """
    if not s or s.count("=") != 1:
        return s
    return s.split("=", 1)[1].strip() if _ASSIGN_LHS_RE.match(s) else s


def _split_top_level(s: str, pattern: "re.Pattern[str]") -> "list[str]":
    """Split on `pattern`, but only where bracket depth is zero.

    This is what keeps `f(x, y)`, `Matrix([[1, 2], [3, 4]])` and
    `\\frac{a}{b}` intact while still splitting `1+sqrt(3), 1-sqrt(3)`.
    """
    parts, depth, last = [], 0, 0
    i = 0
    while i < len(s):
        ch = s[i]
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        elif depth == 0:
            m = pattern.match(s, i)
            if m and m.end() > m.start():
                parts.append(s[last:i])
                last = i = m.end()
                continue
        i += 1
    parts.append(s[last:])
    return [p.strip() for p in parts if p and p.strip()]


def _unwrap_container(s: str) -> str:
    """Peel ONE layer of set/tuple/list packaging, if it wraps the whole thing.

    `Tuple(a, b)`, `Matrix([[..]])`, `{a, b}`, `\\{a, b\\}`, `[a, b]`,
    `(a, b)` all denote "these values" on these papers. A wrapper only counts
    when it closes at the very end, so `(a+b)*(c+d)` is left alone.
    """
    s = s.strip()
    for head in ("Tuple", "Matrix", "FiniteSet", "List", "Set"):
        if s.startswith(head + "(") and s.endswith(")"):
            return s[len(head) + 1:-1].strip()
    for lo, hi in _SET_WRAPPERS:
        if s.startswith(lo) and s.endswith(hi):
            inner = s[len(lo):-len(hi)]
            # only a real wrapper if depth never returns to 0 partway through
            depth = 0
            for ch in inner:
                if ch in "([{":
                    depth += 1
                elif ch in ")]}":
                    depth -= 1
                    if depth < 0:
                        return s
            if depth == 0:
                return inner.strip()
    return s


def _expand_pm(s: str) -> "list[str]":
    """`\\pm 1` -> ['1', '-1']; `a \\pm b` -> ['a + b', 'a - b'].

    Handles one `\\pm`/`\\mp`/`±` per component, which is all that occurs in
    this corpus.
    """
    m = re.search(r"(\\pm|\\mp|\u00b1)", s)
    if not m:
        return [s]
    lhs, rhs = s[:m.start()].strip(), s[m.end():].strip()
    if not rhs:
        return [s]
    if not lhs:
        return [rhs, f"-({rhs})"]
    return [f"{lhs} + ({rhs})", f"{lhs} - ({rhs})"]


def latex_to_expr(s: str) -> str:
    """Rewrite the LaTeX subset these keys use into sympy-parseable text.

    Not a general LaTeX parser: \\frac, \\sqrt (including the nth-root form
    `\\sqrt[4]{2}`), Greek macros, \\cdot and the brace-to-paren collapse are
    what actually appear.
    """
    s = _apply_unicode(_strip_decoration(s))
    s = s.replace("\\cdot", "*").replace("\\times", "*")
    s = re.sub(r"\\(?:infty|infin)\b", "oo", s)
    s = re.sub(r"\\(?:lambda)\b", "lamda", s)   # sympy spells it without the b
    # parenthesize an unparenthesized application FIRST -- `\sin\theta` must
    # become `sin(theta)`, not the single symbol `sintheta`.
    for _ in range(4):
        before = s
        s = _LATEX_FUNC_APPLY_RE.sub(
            lambda m: f"{m.group(1)}({m.group(2).strip('{}')})", s)
        if s == before:
            break
    # Padded with spaces on purpose: two adjacent macros mean a PRODUCT, and
    # substituting them bare welds them into one symbol -- `\pi\sqrt{6}` became
    # `pisqrt(6)`. With the spaces, sympy's implicit-multiplication transform
    # reads `pi sqrt(6)` as pi*sqrt(6).
    for name in _GREEK_MACROS:
        s = re.sub(r"\\" + name + r"\b", " " + name + " ", s)
    s = re.sub(r"\\(" + "|".join(_LATEX_FUNCS) + r")\b", r"\1", s)
    # innermost-first, interleaved: the brace matcher is non-recursive, so
    # \frac{5\sqrt{2}}{2} only becomes matchable once its \sqrt{2} collapses.
    for _ in range(8):
        before = s
        s = re.sub(r"\\sqrt\s*\[\s*([^\]]*)\s*\]\s*\{([^{}]*)\}", r"((\2)**(1/(\1)))", s)
        s = re.sub(r"\\sqrt\s*\{([^{}]*)\}", r"sqrt(\1)", s)
        s = re.sub(r"\\sqrt\s*(\w)", r"sqrt(\1)", s)
        s = re.sub(r"\\frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}", r"((\1)/(\2))", s)
        s = re.sub(r"\\d?frac\s*(\d)\s*(\d)", r"((\1)/(\2))", s)
        if s == before:
            break
    s = s.replace("^", "**").replace("{", "(").replace("}", ")")
    s = re.sub(r"\\[A-Za-z]+", " ", s)          # any macro left carries no value
    return re.sub(r"\s+", " ", s).strip()


def normalize_component(s: str) -> str:
    """One scalar value, reduced to comparable form."""
    s = _strip_units(_strip_decoration(_apply_unicode(s or "")))
    s = strip_assignment(s)
    s = _strip_units(s)
    return s.strip().strip(",;").strip()


# Alternation words and plain list separators, in one pass. Splitting is
# depth-aware (see _split_top_level), so `f(x, y)` is never torn apart.
_SPLIT_RE = re.compile(_ALT_SEP_RE.pattern + r"|[,;]", re.IGNORECASE)


def _atomize(s: str, depth: int = 0) -> "list[str]":
    """Peel containers and split separators until neither does anything more.

    Recursion is what makes a nested container work: `Matrix([[-3, 1], [-7, 2]])`
    needs unwrap -> split -> unwrap -> split before its four entries are
    reachable, and a single pass stopped at `['-3, 1', '-7, 2']`.
    """
    s = s.strip()
    if not s or depth > 8:
        return [s] if s else []
    inner = _unwrap_container(s)
    parts = _split_top_level(inner, _SPLIT_RE)
    if len(parts) > 1:
        out: "list[str]" = []
        for p in parts:
            out.extend(_atomize(p, depth + 1))
        return out
    if inner != s:
        return _atomize(inner, depth + 1)
    return [s]


def decompose(s: str) -> "list[str]":
    """The set of values an answer string denotes, as normalized components.

    `b=6+\\sqrt{11}, c=6-\\sqrt{11}` -> ['6+\\sqrt{11}', '6-\\sqrt{11}']
    `\\pm 1`                          -> ['1', '-(1)']
    `2*x + 1`                        -> ['2*x + 1']
    """
    s = _strip_decoration(_apply_unicode(s or "")).strip()
    out: "list[str]" = []
    for piece in _atomize(s):
        piece = normalize_component(piece)
        if piece:
            out.extend(p for p in (x.strip() for x in _expand_pm(piece)) if p)
    return out or [normalize_component(s)]


def _parse(s: str):
    import sympy
    from sympy.parsing.sympy_parser import (
        implicit_multiplication_application, parse_expr, standard_transformations,
    )
    tf = standard_transformations + (implicit_multiplication_application,)
    # `i` -> the imaginary unit. ITA keys write complex roots as
    # `-\frac{1}{2}+\frac{\sqrt{3}}{2}i` while models write `I*sqrt(3)/2`, and
    # without this the key's `i` parses as a free symbol and the two never
    # meet. Applied to BOTH sides, so a paper using `i` as an index compares
    # against a claim using `i` as an index on the same footing.
    return parse_expr(latex_to_expr(s), transformations=tf, evaluate=True,
                      local_dict={"I": sympy.I, "i": sympy.I, "oo": sympy.oo,
                                  "pi": sympy.pi, "E": sympy.E})


def _norm_str(s: str) -> str:
    return re.sub(r"\s+", "", s or "").lower()


def components_equal(a: str, b: str) -> bool:
    """Two single values, compared symbolically with a string fallback."""
    if _norm_str(latex_to_expr(a)) == _norm_str(latex_to_expr(b)):
        return True
    try:
        import sympy
        ea, eb = _parse(a), _parse(b)
        if ea == eb:
            return True
        diff = sympy.simplify(ea - eb)
        if diff == 0:
            return True
        # `simplify` gives up on some nested radicals that `nsimplify`/numeric
        # evaluation settles; a numeric check is sound here because both sides
        # are closed-form constants when it succeeds.
        try:
            d = complex(sympy.N(diff, 30))
            if abs(d) < 1e-20:
                return True
        except (TypeError, ValueError):
            pass
        return False
    except Exception:
        return _norm_str(a) == _norm_str(b)


def expressions_match(claimed: str, key: str) -> bool:
    """True when the claim denotes the same value(s) as the key.

    Single-valued on both sides -> symbolic equivalence. Multi-valued ->
    equal SETS, matched pairwise (see the module docstring on set semantics).
    A claim listing fewer values than the key is wrong: ITA questions that
    ask for two quantities are not half-answered correctly.
    """
    if claimed is None or key is None:
        return False
    if _norm_str(claimed) == _norm_str(key):
        return True

    ca, ka = decompose(claimed), decompose(key)
    if not ca or not ka:
        return False

    if len(ca) == 1 and len(ka) == 1:
        return components_equal(ca[0], ka[0])

    # Arity first: a claim listing a different NUMBER of values than the key is
    # wrong even if every value it does list is keyed. Without this a claim of
    # all four roots would satisfy a two-root key by covering it.
    if len(ca) != len(ka):
        return False

    # set equality: every key value is claimed, and every claimed value is
    # keyed. Quadratic, but these lists are never longer than a handful.
    def covered(xs, ys):
        return all(any(components_equal(x, y) for y in ys) for x in xs)

    return covered(ka, ca) and covered(ca, ka)
