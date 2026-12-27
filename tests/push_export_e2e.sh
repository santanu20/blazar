#!/bin/sh
# End-to-end test for scripts/push-export.sh against a local bare remote
# and stubbed toolchain commands.
#
# Proves, without touching GitHub, the real remote or the toolchain:
#   1. gate order - hygiene, fmt, host clippy, tests all run before the
#      push, and the remote proof comes right after it
#   2. cross targets - every target installed for the toolchain other
#      than the host gets its own clippy run, before the push
#   3. red cross target - stops the publish before git push, naming the
#      target; the remote stays untouched and the tests never run
#   4. host only - nothing besides the host is installed: no cross run,
#      and the log says those platforms were not checked
#   5. BLAZAR_PUSH_TARGETS - names the targets to check instead of the
#      installed ones
#   6. CI pointer - a publish ends with the CI runs of the pushed
#      commit; without gh, or before GitHub lists a run, it still says
#      to read CI
#
# Requires: git, sh. cargo, rustc, rustup, gh and sleep are stubbed.

set -eu

ROOT=$(CDPATH='' cd -- "$(dirname -- "$0")/.." && pwd)
PUSH_SH="$ROOT/scripts/push-export.sh"
REAL_GIT=$(command -v git)

TMP=$(mktemp -d)
cleanup() { rm -rf "$TMP"; }
trap cleanup EXIT INT TERM

PASS=0
FAIL=0
ok()  { echo "PASS: $1"; PASS=$((PASS + 1)); }
bad() { echo "FAIL: $1"; FAIL=$((FAIL + 1)); }
check() {
    if [ "$2" = "$3" ]; then ok "$1"; else bad "$1 (want [$3], got [$2])"; fi
}
contains() {
    if printf '%s\n' "$2" | grep -qF -- "$3"; then ok "$1"; else bad "$1 (missing [$3])"; fi
}
lacks() {
    if printf '%s\n' "$2" | grep -qF -- "$3"; then bad "$1 (found [$3])"; else ok "$1"; fi
}

# Every command the gate calls is logged to one file, so the order of
# the gates is the order of the lines.
export STUB_LOG="$TMP/calls.log"
: > "$STUB_LOG"
export STUB_REAL_GIT="$REAL_GIT"

BIN="$TMP/bin"
mkdir -p "$BIN" "$TMP/no-gh"
cat > "$BIN/cargo" <<'EOF'
#!/bin/sh
printf 'cargo %s\n' "$*" >> "$STUB_LOG"
if [ -n "${STUB_FAIL_TARGET:-}" ]; then
    case " $* " in
        *" --target $STUB_FAIL_TARGET "*)
            echo "error: could not compile for $STUB_FAIL_TARGET" >&2
            exit 101 ;;
    esac
fi
exit 0
EOF
cat > "$BIN/rustc" <<'EOF'
#!/bin/sh
if [ "$1" = "-vV" ]; then
    printf 'rustc 1.100.0\nhost: %s\n' "${STUB_HOST:-x86_64-unknown-linux-gnu}"
fi
EOF
cat > "$BIN/rustup" <<'EOF'
#!/bin/sh
printf 'rustup %s\n' "$*" >> "$STUB_LOG"
if [ "$1 $2 $3" = "target list --installed" ]; then
    for target in ${STUB_TARGETS:-}; do printf '%s\n' "$target"; done
fi
EOF
cat > "$BIN/gh" <<'EOF'
#!/bin/sh
printf 'gh %s\n' "$*" >> "$STUB_LOG"
if [ "$1 $2" = "run list" ] && [ -n "${STUB_CI_RUNS:-}" ]; then
    printf '%s\n' "$STUB_CI_RUNS"
fi
EOF
cat > "$BIN/git" <<'EOF'
#!/bin/sh
printf 'git %s\n' "$*" >> "$STUB_LOG"
exec "$STUB_REAL_GIT" "$@"
EOF
printf '#!/bin/sh\nexit 0\n' > "$BIN/sleep"
chmod +x "$BIN"/*

# A checkout holding the real publish script, a hygiene stub that only
# reports what it was asked, and a bare repo as its remote. The stub
# git wrapper stays on PATH, so the script's git calls land in the log.
export GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_SYSTEM=/dev/null
export PATH="$BIN:$PATH"
export GIT_AUTHOR_NAME=publish-e2e GIT_AUTHOR_EMAIL=publish-e2e@example.invalid
export GIT_COMMITTER_NAME=publish-e2e GIT_COMMITTER_EMAIL=publish-e2e@example.invalid
WORK=
REMOTE=
new_repo() {
    WORK="$TMP/work-$1"
    REMOTE="$TMP/remote-$1.git"
    mkdir -p "$WORK/scripts"
    git init -q --bare "$REMOTE"
    git init -q -b main "$WORK"
    cp "$PUSH_SH" "$WORK/scripts/push-export.sh"
    cat > "$WORK/scripts/check_hygiene.sh" <<'EOF'
#!/bin/sh
printf 'hygiene GLYPH_GATE_BASE=%s\n' "${GLYPH_GATE_BASE:-}" >> "$STUB_LOG"
EOF
    git -C "$WORK" remote add origin "$REMOTE"
    git -C "$WORK" add scripts
    git -C "$WORK" commit -q -m "publish gate under test"
}

# publish <repo-name> [VAR=value ...]: runs the real script from the
# checkout; its output lands in $OUT, its exit status in $RC.
OUT=
RC=
publish() {
    [ -d "$TMP/work-$1" ] || { echo "FAIL: no checkout named $1"; exit 1; }
    shift
    : > "$STUB_LOG"
    OUT=$(cd "$WORK" && env "$@" sh scripts/push-export.sh 2>&1) && RC=0 || RC=$?
}

# line <prefix>: number of the first logged call starting with the
# prefix, empty when the call never happened.
line() {
    grep -n -m1 -- "^$1" "$STUB_LOG" | cut -d: -f1 || true
}

# call <prefix>: the first logged call starting with the prefix, empty
# when the call never happened.
call() {
    grep -m1 -- "^$1" "$STUB_LOG" || true
}

HOST_CLIPPY='cargo clippy --workspace --all-targets --all-features --quiet -- -D warnings'
WINDOWS_CLIPPY='cargo clippy --workspace --all-targets --all-features --quiet --target x86_64-pc-windows-gnu -- -D warnings'
MAC_CLIPPY='cargo clippy --workspace --all-targets --all-features --quiet --target aarch64-apple-darwin -- -D warnings'

echo "case 1: gate order, then the push, then the CI runs"
new_repo one
publish one STUB_TARGETS="x86_64-unknown-linux-gnu x86_64-pc-windows-gnu aarch64-apple-darwin" \
    STUB_CI_RUNS='ci.yml: queued  https://github.com/example/blazar/actions/runs/1'
check "case 1: exits 0" "$RC" 0
hygiene=$(line 'hygiene GLYPH_GATE_BASE=origin/main')
fmt=$(line 'cargo fmt --all --check')
clippy=$(line "$HOST_CLIPPY")
windows=$(line "$WINDOWS_CLIPPY")
mac=$(line "$MAC_CLIPPY")
tests=$(line 'cargo nextest run --workspace')
push=$(line 'git push origin main:main')
remote=$(line 'git ls-remote origin refs/heads/main')
ci=$(line 'gh run list --commit')
ordered=yes
prev=0
for n in "$hygiene" "$fmt" "$clippy" "$windows" "$mac" "$tests" "$push" "$remote" "$ci"; do
    if [ -z "$n" ] || [ "$n" -le "$prev" ]; then ordered=no; fi
    [ -n "$n" ] && prev=$n
done
check "case 1: hygiene, fmt, host clippy, cross clippy, tests, push, proof, CI - in that order" "$ordered" yes
sha=$("$REAL_GIT" -C "$WORK" rev-parse main)
short=$("$REAL_GIT" -C "$WORK" rev-parse --short main)
contains "case 1: the proof names the published commit" "$OUT" "published $short -> main (verified via ls-remote)"
contains "case 1: the CI pointer says to read it" "$OUT" "read it before building on top"
contains "case 1: the CI runs are listed" "$OUT" "https://github.com/example/blazar/actions/runs/1"
contains "case 1: GitHub is asked for the pushed commit" "$(call 'gh run list')" "gh run list --commit $sha"
contains "case 1: the remote holds the commit" "$("$REAL_GIT" -C "$REMOTE" rev-parse refs/heads/main)" "$sha"

echo "case 2: the host target gets no cross run"
lacks "case 2: no clippy for the host triple" "$(cat "$STUB_LOG")" "--target x86_64-unknown-linux-gnu"

echo "case 3: a red cross target stops before the push"
new_repo three
publish three STUB_TARGETS="x86_64-unknown-linux-gnu x86_64-pc-windows-gnu" STUB_FAIL_TARGET=x86_64-pc-windows-gnu
if [ "$RC" -ne 0 ]; then ok "case 3: exits non-zero"; else bad "case 3: exits non-zero (got 0)"; fi
contains "case 3: the output names the target" "$OUT" "clippy for target x86_64-pc-windows-gnu"
contains "case 3: the compiler error is shown" "$OUT" "could not compile for x86_64-pc-windows-gnu"
lacks "case 3: nothing was pushed" "$(cat "$STUB_LOG")" "git push"
lacks "case 3: the tests never ran" "$(cat "$STUB_LOG")" "cargo nextest run"
refs=$("$REAL_GIT" -C "$REMOTE" for-each-ref --format='%(refname)' refs/heads)
check "case 3: the remote has no branch" "$refs" ""

echo "case 4: only the host installed"
new_repo four
publish four STUB_TARGETS="x86_64-unknown-linux-gnu"
check "case 4: exits 0" "$RC" 0
lacks "case 4: no cross run" "$(cat "$STUB_LOG")" "--target"
contains "case 4: the log says the other platforms were not checked" "$OUT" "were not checked"
contains "case 4: the push still happened" "$OUT" "verified via ls-remote"

echo "case 5: BLAZAR_PUSH_TARGETS names the targets"
new_repo five
publish five STUB_TARGETS="x86_64-unknown-linux-gnu x86_64-pc-windows-gnu" BLAZAR_PUSH_TARGETS="aarch64-apple-darwin"
check "case 5: exits 0" "$RC" 0
mac=$(line "$MAC_CLIPPY")
check "case 5: the named target is checked" "${mac:+yes}" yes
lacks "case 5: the installed one is skipped" "$(cat "$STUB_LOG")" "--target x86_64-pc-windows-gnu"

echo "case 6: no CI run listed yet, and no gh"
new_repo six
publish six STUB_TARGETS="x86_64-unknown-linux-gnu"
check "case 6a: exits 0" "$RC" 0
contains "case 6a: still says to read CI" "$OUT" "read it before building on top"
check "case 6b: without gh the publish succeeds" "$(cd "$WORK" && env PATH="$TMP/no-gh:$PATH" STUB_TARGETS=x86_64-unknown-linux-gnu sh scripts/push-export.sh > "$TMP/out-no-gh" 2>&1 && echo 0 || echo 1)" 0
contains "case 6b: still says to read CI" "$(cat "$TMP/out-no-gh")" "read it before building on top"

echo "push_export_e2e: $PASS passed, $FAIL failed"
[ "$FAIL" -eq 0 ]
