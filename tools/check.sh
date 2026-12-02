#!/bin/bash
# The checks of a change, the same each time (docs: the developer notes; needs pip install -e ".[all,dev]").
#
#   tools/check.sh           quick (about a minute): lint (errors, closures over a loop variable), mypy on the kernel,
#                            the architecture tests and the ratchets — what a commit must pass
#   tools/check.sh --changed the quick checks and the tests the changes can reach (pytest-testmon, --slow included):
#                            while working; a change it cannot follow (a compiled kernel, a data file) runs every test
#   tools/check.sh --full    the quick checks, the docs (warnings are errors) and the whole suite with --slow, on a
#                            committed tree; on success it stamps the commit, and a push of an unstamped commit is
#                            refused (the pre-push hook, when installed: tools/check.sh --install-hooks)
#   tools/check.sh --land B  fast-forward the branch checked out here to branch B, only when B's tip passed --full
#                            (a branch that is never pushed — the interface's — lands this way, as a push would)
#
# A tree with the interface (src/loudpy/ui) is checked the same way: its lint and mypy counts may only go down
# (tests/test_ui_quality.py), and --full runs its browser tests too (Playwright and its Chromium are then needed).
#
# The suites run in CHECK_WORKERS processes (pytest-xdist; default 4: on 8 GB, more workers would swap), each test
# file whole in one of them (its module fixtures computed once).
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
export NUMBA_CACHE_DIR=${NUMBA_CACHE_DIR:-/tmp/loudpy_numba} MPLBACKEND=Agg
# this tree's loudpy: in another worktree the editable install would import the main checkout's — the suite would
# then check (and stamp) code other than this commit's
export PYTHONPATH="$(pwd -P)/src${PYTHONPATH:+:$PYTHONPATH}"
imported=$(python3 -c "import loudpy, pathlib; print(pathlib.Path(loudpy.__file__).resolve().parent)")
if [[ "$imported" != "$(pwd -P)/src/loudpy" ]]; then
  echo "check: python3 imports loudpy from $imported, not from this tree ($(pwd -P)/src/loudpy)" >&2
  exit 1
fi
STAMPS="$(git rev-parse --path-format=absolute --git-common-dir)/loudpy-checked"

if [[ "${1:-}" == "--install-hooks" ]]; then        # git's own hooks: shared by every worktree of this clone
  hooks="$(git rev-parse --path-format=absolute --git-common-dir)/hooks"
  printf '#!/bin/bash\n# loudpy: a commit passes the quick checks (tools/check.sh)\nexec "$(git rev-parse --show-toplevel)/tools/check.sh"\n' > "$hooks/pre-commit"
  cat > "$hooks/pre-push" <<'EOF'
#!/bin/bash
# loudpy: a commit is pushed only once tools/check.sh --full passed on exactly it
stamps="$(git rev-parse --path-format=absolute --git-common-dir)/loudpy-checked"
while read -r _ sha _ _; do
  [[ "$sha" =~ ^0+$ ]] && continue                                  # (a deleted ref)
  if [[ ! -e "$stamps/$sha" ]]; then
    echo "pre-push: $sha has not passed tools/check.sh --full (the whole suite, docs, lint, types): run it first" >&2
    exit 1
  fi
done
EOF
  chmod +x "$hooks/pre-commit" "$hooks/pre-push"
  echo "installed: $hooks/pre-commit (quick checks), $hooks/pre-push (the full check's stamp)"
  exit 0
fi

if [[ "${1:-}" == "--land" ]]; then                 # a never-pushed branch lands only once its tip passed --full
  tip=$(git rev-parse --verify "${2:?check --land BRANCH}^{commit}")
  if [[ ! -e "$STAMPS/$tip" ]]; then
    echo "check --land: $2 ($tip) has not passed tools/check.sh --full: run it in that branch's tree first" >&2
    exit 1
  fi
  exec git merge --ff-only "$tip"
fi

full=0 changed=0
case "${1:-}" in
  --full) full=1 ;;
  --changed) changed=1 ;;
  "") ;;
  *) echo "check: unknown option ${1} (none, --changed, --full, --land BRANCH or --install-hooks)" >&2; exit 2 ;;
esac
interface=0
[[ -d src/loudpy/ui ]] && interface=1
parallel=(-n "${CHECK_WORKERS:-4}" --dist loadfile)
if (( full )) && [[ -n "$(git status --porcelain --untracked-files=no)" ]]; then
  echo "check --full: commit first — the stamp names a commit, and the tree must be that commit" >&2
  exit 1
fi

echo "· lint (errors, closures over a loop variable)"
# (the tracked files: what a commit holds — never a folder's untracked scripts)
git ls-files -z -- 'src/*.py' 'tests/*.py' 'examples/*.py' |
  xargs -0 python3 -m ruff check --select F,E9,B023 --output-format=concise --quiet
echo "· types (mypy: the kernel must be clean)"
types=$(python3 -m mypy --no-error-summary --show-error-codes 2>&1 | grep ": error:" || true)
kernel=$(grep -v "^src/loudpy/ui/" <<< "$types" | grep . || true)
if [[ -n "$kernel" ]]; then echo "$kernel" >&2; exit 1; fi
ui=$(grep -c "^src/loudpy/ui/" <<< "$types" || true)
# (the interface's count is held by its ratchet, tests/test_ui_quality.py: handed over, mypy runs once)
export LOUDPY_UI_MYPY_ERRORS=$ui
(( ui > 0 )) && echo "  (the interface: $ui mypy error(s), held by its ratchet)"
echo "· architecture and ratchets"
python3 -m pytest -q -p no:cacheprovider tests/test_ratchets.py tests/test_typing.py tests/test_layers.py \
  tests/test_code_quality.py \
  $(ls tests/test_ui_quality.py 2>/dev/null || true)

if (( changed )); then
  # pytest-testmon keeps, per test, the Python lines it ran (.testmondata, this tree's own) and runs again only the
  # tests whose lines changed, and the ones that failed. It cannot follow two kinds of change: the compiled kernels
  # (Numba: their lines never run as Python) and data files (meshes, references, materials, geometries) — when one of
  # those differs from the last run here, every test runs (and the record is made again). Nor code a test runs in a
  # child Python (marked child_python): those tests run each time.
  inputs="$(git rev-parse --path-format=absolute --git-dir)/loudpy-testmon-inputs"
  # (a tracked file deleted from the tree is a line of its own, shasum's message: a change too)
  now=$( { git ls-files -z -- 'src/*.py' | xargs -0 grep -l -E '^[[:space:]]*@(numba\.)?(njit|jit)\b' || true
           git ls-files -- src tests examples | grep -v '\.py$'; } |
         sort -u | tr '\n' '\0' | xargs -0 shasum 2>&1 || true)
  testmon=(--testmon --testmon-forceselect)       # (forceselect: testmon turns its selection off under -m otherwise)
  if [[ ! -s .testmondata ]]; then
    echo "· every test (no record of what each test runs yet: this run makes it)"
    testmon=(--testmon-noselect)
  elif [[ "$now" != "$(cat "$inputs" 2>/dev/null)" ]]; then
    echo "· every test — changed since the last run, and not followed by testmon:"
    diff <(cat "$inputs" 2>/dev/null) <(echo "$now") | grep '^>' | awk '{print "    " $3}' || true
    testmon=(--testmon-noselect)
  else
    echo "· the tests the changes reach (pytest-testmon), and those that run a child Python"
  fi
  s1=0 s2=0
  COVERAGE_CORE=sysmon python3 -m pytest -q --slow -p no:cacheprovider "${parallel[@]}" "${testmon[@]}" \
    -m "not child_python" || s1=$?
  if (( s1 <= 1 || s1 == 5 )); then echo "$now" > "$inputs"; fi    # (the run went through: the record is current)
  python3 -m pytest -q --slow -p no:cacheprovider "${parallel[@]}" -m child_python || s2=$?
  for s in $s1 $s2; do (( s == 0 || s == 5 )) || exit 1; done         # (5: no test to run)
  echo "changed check passed (not a stamp: tools/check.sh --full before a push)"
fi

if (( full )); then
  sha=$(git rev-parse HEAD)
  echo "· docs (warnings are errors)"
  python3 -m sphinx -b html -W -q docs "$(mktemp -d)"
  browser=()
  if (( interface )); then                          # (the interface: its browser tests are part of its suite)
    if ! python3 -c "import playwright" 2>/dev/null; then
      echo "check --full: the interface's browser tests need Playwright (pip install playwright; playwright install" \
           "chromium)" >&2
      exit 1
    fi
    browser=(--browser)
  fi
  echo "· the whole suite (--slow${browser[@]+ --browser}, ${CHECK_WORKERS:-4} processes)"
  # (${a[@]+"${a[@]}"}: an empty array under set -u in macOS's bash 3.2)
  python3 -m pytest -q --slow -p no:cacheprovider "${parallel[@]}" ${browser[@]+"${browser[@]}"}
  mkdir -p "$STAMPS" && touch "$STAMPS/$sha"
  echo "full check passed on $sha (stamped: it may be pushed)"
fi
