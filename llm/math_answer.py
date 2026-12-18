"""Final-answer checker shared by data preparation, the GRPO reward and evaluation.

Rule from the proposal: take the final ``\\boxed{}`` answer (after ``</think>`` when the
response has one) and score mathematical equivalence with math-verify; a trailing percent
sign is ignored when that comparison fails (25\\% = 25, see is_equivalent). Unfinished,
missing or unparseable answers get reward 0. Every caller uses this one module so the
training reward and the evaluation can never disagree. In open-r1's response format
(``<think>...</think><answer>...</answer>``) the answer region is the <answer> block; the
rule does not require the tags, which the separate format reward checks.
"""
import logging, multiprocessing as mp, os, queue, re

import math_verify.grader as _grader
import math_verify.parser as _parser
from math_verify import ExprExtractionConfig, LatexExtractionConfig, parse, verify

if os.name != "posix":
    # math-verify 0.5.2 wraps every parse/compare in a timeout. Off POSIX that timeout starts a
    # new process per call around a local function, which Windows cannot pickle, so every parse
    # quietly fails. Disable it here; GuardedChecker below gives a process-level timeout instead.
    _grader.timeout = _parser.timeout = lambda timeout_seconds=None: (lambda f: f)
    _parser.parse_latex_with_timeout.cache_clear(); _parser.parse_expr_with_timeout.cache_clear()
logging.getLogger("math_verify").setLevel(logging.ERROR)
logging.getLogger("latex2sympy2_extended").setLevel(logging.ERROR)

_BOX = re.compile(r"\\(?:boxed|fbox)(?![A-Za-z])")
_CONFIG = [LatexExtractionConfig(boxed_match_priority=0), ExprExtractionConfig()]


def last_boxed(text):
    """Content of the last \\boxed{...} (or \\fbox{...}); braces matched, escaped braces skipped."""
    if not text: return None
    starts = [m.end() for m in _BOX.finditer(text)]
    if not starts: return None
    i = starts[-1]
    while i < len(text) and text[i].isspace(): i += 1
    if i >= len(text): return None
    if text[i] != "{":  # "\boxed 5" form
        m = re.match(r"[^\s$]+", text[i:]); return m.group(0) if m else None
    depth, j = 0, i
    while j < len(text):
        c = text[j]
        if c == "\\": j += 2; continue
        if c == "{": depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0: return text[i + 1:j].strip() or None
        j += 1
    return None  # unclosed box: the answer is missing


def answer_region(text):
    """Text after the last </think>, or the whole response when it has none."""
    k = text.rfind("</think>")
    return text[k + len("</think>"):] if k >= 0 else text


def extract_answer(text): return last_boxed(answer_region(text or ""))


def gold_from_solution(solution):
    """Gold answer of a MATH reference solution: its last boxed expression."""
    return last_boxed(solution)


def normalize_answer(s):
    """Conservative string normalisation, used for a fast exact-match path and as a label."""
    s = s.strip().rstrip(".").strip().strip("$").strip()
    s = re.sub(r"\\(?:left|right)(?![A-Za-z])", "", s)
    s = re.sub(r"\\[,;:! ]", "", s).replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    return re.sub(r"\s+", "", s).rstrip(".")


def _parse(s):
    try: return parse("\\boxed{" + s + "}", extraction_config=_CONFIG, extraction_mode="first_match")
    except Exception: return []


def _equivalent(pred, gold):
    a, b = normalize_answer(pred), normalize_answer(gold)
    if a and a == b: return True
    g, p = _parse(gold), _parse(pred)
    if not g or not p: return False
    try: return bool(verify(g, p))
    except Exception: return False


_PERCENT = re.compile(r"\\?%$")


def strip_percent(s):
    """The normalised answer without a trailing percent sign (25\\% or 25% -> 25)."""
    return _PERCENT.sub("", normalize_answer(s))


def is_equivalent(pred, gold):
    """Equivalence of two final answers: exact match after normalisation, else math-verify. When
    that fails and either side ends in a percent sign, both are compared again without it, as
    Qwen's evaluation scripts do: math-verify reads 25\\% as 0.25, so 0.25 = 25\\% already holds,
    and the second pass adds 25\\% = 25. Answers without a percent sign are unaffected."""
    if pred is None or gold is None: return False
    if _equivalent(pred, gold): return True
    p, g = strip_percent(pred), strip_percent(gold)
    return (p, g) != (normalize_answer(pred), normalize_answer(gold)) and bool(p) and bool(g) and _equivalent(p, g)


def gold_is_valid(gold):
    """A usable gold answer parses and is equivalent to itself."""
    if not gold: return False
    g = _parse(gold)
    try: return bool(g) and bool(verify(g, g))
    except Exception: return False


def score_response(text, gold, finished=True):
    """(reward, parsed answer label). Reward is 1.0 only for a finished response whose final
    boxed answer is equivalent to the gold answer; everything else scores 0.0."""
    if not finished: return 0.0, None
    pred = extract_answer(text)
    if pred is None: return 0.0, None
    return (1.0 if is_equivalent(pred, gold) else 0.0), normalize_answer(pred)


def _worker(inq, outq):
    outq.put(("ready", None))
    fns = {"score": score_response, "equiv": is_equivalent, "gold": gold_is_valid}
    while True:
        job = inq.get()
        if job is None: return
        kind, args = job
        try: outq.put((True, fns[kind](*args)))
        except Exception as e: outq.put((False, repr(e)))


class GuardedChecker:
    """Runs the checker in a child process with a per-call timeout.

    math-verify's own timeout only works on POSIX in the main thread, and a pathological
    expression can hang sympy. A call that exceeds ``timeout`` kills the worker, restarts it,
    counts the event in ``self.timeouts`` and returns the failing default.
    """
    def __init__(self, timeout=10.0):
        self.timeout, self.timeouts, self.calls = timeout, 0, 0
        self._ctx = mp.get_context("spawn"); self._start()

    def _start(self):
        self._in, self._out = self._ctx.Queue(), self._ctx.Queue()
        self._proc = self._ctx.Process(target=_worker, args=(self._in, self._out), daemon=True)
        self._proc.start()
        if self._out.get(timeout=300)[0] != "ready": raise RuntimeError("checker worker failed to start")

    def _call(self, kind, args, default):
        self.calls += 1; self._in.put((kind, args))
        try: ok, res = self._out.get(timeout=self.timeout)
        except queue.Empty:
            self.timeouts += 1; self._proc.kill(); self._proc.join(); self._start(); return default
        return res if ok else default

    def score(self, text, gold, finished=True): return self._call("score", (text, gold, finished), (0.0, None))
    def equivalent(self, pred, gold): return self._call("equiv", (pred, gold), False)
    def gold_ok(self, gold): return self._call("gold", (gold,), False)

    def close(self):
        if self._proc.is_alive():
            self._in.put(None); self._proc.join(10)
            if self._proc.is_alive(): self._proc.kill()

    def __enter__(self): return self
    def __exit__(self, *exc): self.close()
