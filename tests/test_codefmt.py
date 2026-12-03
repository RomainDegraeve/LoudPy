"""Generated scripts stay readable: long calls one argument per line, lists of numbers filling their lines, strings
never cut, the code unchanged."""
import ast

from loudpy.codefmt import wrap, wrap_lines


def test_long_calls_are_wrapped_and_unchanged():
    line = ("    res = study.solve(freqs=np.geomspace(20.0, 20000.0, 400), remesh=lp.PerWavelength(bands=["
            + ", ".join(f"{20.0 * 2 ** k:g}" for k in range(12)) + "], folder=HERE / 'meshes (a, b)', c=344.0))")
    out = wrap(line, 100)
    assert len(out) > 3 and all(len(x) <= 100 for x in out)
    assert out[0] == "    res = study.solve(" and out[-1] == "    )"
    assert "        freqs=np.geomspace(20.0, 20000.0, 400)," in out and "            folder=HERE / 'meshes (a, b)'," in out
    same = ast.dump(ast.parse(line.strip()))
    assert ast.dump(ast.parse("\n".join(x[4:] for x in out))) == same        # the same code
    assert wrap("x = f(1)", 100) == ["x = f(1)"]
    assert wrap_lines(["a = 1\nb = 2"]) == ["a = 1", "b = 2"]
    s = "x = '" + "y" * 120 + "'"                                            # a string is never cut
    assert wrap(s) == [s]


def test_a_parenthesised_expression_or_a_subscript_stays_one_when_wrapped():
    """A long `on=(a | b | …)` wrapped became `on=(\\n a | b …,\\n)`, a tuple: the model's script failed when it ran
    (TypeError, a tuple selector). An expression in brackets, or a subscript, gets no trailing comma; a call, a list,
    a tuple keep theirs."""
    sel = " | ".join(f"Near(({0.01 * k:.5f}, {-0.001 * k:.5f}))" for k in range(1, 9))
    cases = [f"    FluidStructure(name='fs', on=({sel}))",                 # a parenthesised expression
             f"    x = table[{sel}]",                                         # a subscript
             f"    y = ({sel},)",                                             # a tuple of one
             f"    z = [{sel}]"]                                              # a list of one
    for line in cases:
        out = wrap(line, 100)
        assert len(out) > 1, line
        assert ast.dump(ast.parse("\n".join(x[4:] for x in out))) == ast.dump(ast.parse(line.strip())), out
