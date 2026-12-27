#!/bin/sh
# Publishes the dev branch with the full logical history behind the
# publish gates (the squash-mirror flow retired once history was
# purged of secrets). Hygiene, fmt, clippy (the host and every other
# installed target), tests, and a credential-shape scan on the exact
# tree being pushed run as hard blockers - any failure stops before
# anything reaches the remote.
#
# Flow: clean-tree check -> hygiene -> fmt/clippy (host, then the other
# targets)/MSRV check/stable canary/tests -> credential scan on the
# HEAD tree -> push
# (fast-forward only; a diverged remote aborts loudly) ->
# remote-sha verification -> the CI runs to read.
#
# Environment:
#   BLAZAR_PUSH_REMOTE  remote name (default: origin)
#   BLAZAR_PUSH_FROM    local branch to publish (default: main)
#   BLAZAR_PUSH_TO      remote branch (default: main)
#   BLAZAR_PUSH_FAST    set to 1 to skip the MSRV check, the stable
#                          canary and the test suite (CI already ran
#                          them; never for release pushes)
#   BLAZAR_PUSH_TARGETS space-separated targets for the cross-target
#                          clippy (default: every target installed for
#                          the pinned toolchain other than the host; a
#                          host with no C compiler for one of them
#                          names the ones it can check)
#
# Tags ride separately: git push <remote> --tags

set -eu

remote=${BLAZAR_PUSH_REMOTE:-origin}
src_branch=${BLAZAR_PUSH_FROM:-main}
dst_branch=${BLAZAR_PUSH_TO:-main}

say() { printf 'push-export: %s\n' "$1"; }

# The gates and the push must cover the same commits: refuse to run
# from any checkout other than the publish branch, so work committed
# on a side branch can never silently miss the push.
current_branch=$(git branch --show-current)
if [ "$current_branch" != "$src_branch" ]; then
    say "checked out on '$current_branch', but publishing from '$src_branch'" >&2
    say "merge the work into $src_branch first (git checkout $src_branch && git merge --ff-only $current_branch)" >&2
    exit 1
fi

# The gates validate HEAD; uncommitted tracked changes would publish
# something other than what the gates validated. Untracked files
# never enter the push and are fine to exist; the hygiene gate is told
# so below and checks the commits being pushed, the scope CI checks.
dirty=$(git status --porcelain | { grep -v '^??' || true; })
if [ -n "$dirty" ]; then
    printf '%s\n' "$dirty" >&2
    say "tracked changes not committed - commit or stash first" >&2
    exit 1
fi

# Gates, in fail-fast order (cheapest first). The Rust gates are the
# same commands CI runs, so a green run here means a green run there.
# The glyph gate scopes its new-lines tier to the commits on top of
# the branch being pushed to (what CI diffs against origin/main), so
# another actor's untracked files in a shared checkout cannot block it.
GLYPH_GATE_BASE="$remote/$dst_branch" sh scripts/check_hygiene.sh
cargo fmt --all --check
cargo clippy --workspace --all-targets --all-features --quiet -- -D warnings

# CI's test matrix also compiles the workspace on Windows and macOS. A
# publisher on a Linux or macOS host never compiles for the other one:
# code behind a wrong cfg (an ungated std::os::unix import, a helper
# only that platform calls) passes every gate above and turns the other
# platform's job red after the push. Every target installed for the
# pinned toolchain other than the host gets the same clippy run here,
# so that is caught before anything reaches the remote.
host=$(rustc -vV | sed -n 's/^host: //p')
if [ -n "${BLAZAR_PUSH_TARGETS:-}" ]; then
    cross_targets=$BLAZAR_PUSH_TARGETS
else
    cross_targets=$(rustup target list --installed | grep -vx "$host" || true)
fi
if [ -z "$cross_targets" ]; then
    say "no target besides the host ($host) is installed - the platforms CI builds on besides this one were not checked"
fi
for target in $cross_targets; do
    say "clippy for target $target"
    cargo clippy --workspace --all-targets --all-features --quiet --target "$target" -- -D warnings
done
if [ "${BLAZAR_PUSH_FAST:-0}" != "1" ]; then
    # CI's MSRV job compiles the workspace on the oldest toolchain the
    # workspace says it supports (rust-version in Cargo.toml) and fails
    # the run there. The same compile runs here when that toolchain is
    # installed; a host without it is told, not stopped, because
    # installing a toolchain is not this script's decision.
    msrv=$(sed -n 's/^rust-version *= *"\([^"]*\)"/\1/p' Cargo.toml | head -1)
    if [ -z "$msrv" ]; then
        say "workspace Cargo.toml declares no rust-version" >&2
        exit 1
    fi
    if rustup toolchain list | grep -q "^$msrv-"; then
        say "MSRV floor: check the workspace on toolchain $msrv"
        cargo "+$msrv" check --workspace --all-targets --all-features --quiet
    else
        say "toolchain $msrv (the MSRV floor) is not installed - CI's MSRV job was not checked here"
    fi
    # CI's stable canary reports clippy on the current stable without
    # gating on it (new lints show up run after run). The same report
    # here is advice too: it never stops the push.
    if rustup toolchain list | grep -q '^stable-'; then
        say "stable canary: clippy on the current stable (advice, never a blocker)"
        if ! cargo +stable clippy --workspace --all-targets --all-features --quiet -- -D warnings; then
            say "stable canary: clippy on the current stable is red - the next pin bump has work in it"
        fi
    else
        say "no stable toolchain is installed - the stable canary was not run here"
    fi
    cargo nextest --version >/dev/null 2>&1 || {
        say "cargo-nextest missing - install it with: cargo install cargo-nextest --locked" >&2
        exit 1
    }
    cargo nextest run --workspace
fi

# Credential-shaped scan on the exact tree being pushed (HEAD), not
# the working directory: untracked local files are out of scope.
# git grep exits 0 on a match, 1 when clean, >1 when the scan itself
# failed - everything but 1 aborts.
token_re='ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|sk-[A-Za-z0-9]{20,}'
scan_rc=0
git grep -qE "$token_re" HEAD -- || scan_rc=$?
if [ "$scan_rc" -eq 0 ]; then
    say "credential-shaped token found in the tree to publish - aborting" >&2
    exit 1
elif [ "$scan_rc" -gt 1 ]; then
    say "credential scan could not run (rc=$scan_rc) - aborting" >&2
    exit 1
fi

# Push the real history. Plain push = fast-forward only: a diverged
# remote is an anomaly to reconcile by hand, never steamrolled.
git push "$remote" "$src_branch:$dst_branch"

# Remote proof: the pushed sha must be what the branch now holds.
remote_sha=$(git ls-remote "$remote" "refs/heads/${dst_branch}" | cut -f1)
[ "$remote_sha" = "$(git rev-parse "$src_branch")" ] || {
    say "remote ${dst_branch} does not point at the published commit" >&2
    exit 1
}
say "published $(git rev-parse --short "$src_branch") -> ${dst_branch} (verified via ls-remote)"

# The push starts CI. A red job nobody reads is how the Windows job
# stayed red through two pushes, so the log ends with the runs of this
# commit.
# GitHub takes a few seconds to list them; without gh they are not
# listed, and the publisher is still told to read them.
published_sha=$(git rev-parse "$src_branch")
runs=
if command -v gh >/dev/null 2>&1; then
    attempt=0
    while [ "$attempt" -lt 6 ]; do
        runs=$(gh run list --commit "$published_sha" --limit 10 \
            --json workflowName,status,conclusion,url \
            --jq '.[] | "\(.workflowName): \(.status) \(.conclusion // "") \(.url)"' 2>/dev/null) || runs=
        if [ -n "$runs" ]; then
            break
        fi
        attempt=$((attempt + 1))
        sleep 5
    done
fi
if [ -n "$runs" ]; then
    say "CI for this push (read it before building on top):"
    printf '%s\n' "$runs"
else
    say "no CI run is listed for $published_sha yet - read it before building on top"
fi
