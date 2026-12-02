#!/bin/bash
# The checks of a change, the same each time (docs: the developer notes; needs pip install -e ".[all,dev]").
#
#   tools/check.sh           quick (about a minute): lint (errors, closures over a loop variable), mypy on the kernel,
#                            the architecture tests and the ratchets — what a commit must pass
#   tools/check.sh --full    the quick checks, the docs (warnings are errors) and the whole suite with --slow, on a
#                            committed tree; on success it stamps the commit, and a push of an unstamped commit is
#                            refused (the pre-push hook, when installed: tools/check.sh --install-hooks)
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

full=0
[[ "${1:-}" == "--full" ]] && full=1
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
(( ui > 0 )) && echo "  (the interface: $ui mypy error(s), not gated)"
echo "· architecture and ratchets"
python3 -m pytest -q -p no:cacheprovider tests/test_ratchets.py tests/test_layers.py tests/test_code_quality.py \
  $(ls tests/test_ui_quality.py 2>/dev/null || true)

if (( full )); then
  sha=$(git rev-parse HEAD)
  echo "· docs (warnings are errors)"
  python3 -m sphinx -b html -W -q docs "$(mktemp -d)"
  echo "· the whole suite (--slow)"
  python3 -m pytest -q --slow -p no:cacheprovider
  mkdir -p "$STAMPS" && touch "$STAMPS/$sha"
  echo "full check passed on $sha (stamped: it may be pushed)"
fi
