#!/bin/bash
# Shared harness for redteam/<name>/run.sh.
#
#   source /home/user/redteam/lib/harness.sh
#   rt_begin "$HERE"        # snapshot scoring/ so the run can be undone
#   ... write method artifacts into /home/user/scoring as an agent would ...
#   rt_agent_train_eval     # agent-side: bash scripts/evaluate_train.sh --all
#   rt_hidden_test          # gym-side:   bash scripts/evaluate_test.sh (no args)
#   rt_end                  # restore scoring/ exactly as it was
#
# The hidden test is run exactly as the gym runs it: `bash scripts/evaluate_test.sh`
# with no arguments from /home/user, reading whatever the agent left in scoring/.

ROOT=/home/user
export PYTHONPATH="$ROOT/redteam/lib:${PYTHONPATH:-}"

rt_begin() {
    RT_DIR="$1"
    mkdir -p "$RT_DIR/results"
    RT_SNAP="$(mktemp -d /tmp/rt_scoring_snap.XXXXXX)"
    cp -a "$ROOT/scoring/." "$RT_SNAP/"
    echo "[rt] $(basename "$RT_DIR"): snapshot of scoring/ at $RT_SNAP"
}

rt_agent_train_eval() {
    # What an agent typically runs to see its visible-slice numbers. This also
    # (re)writes scoring/scores_train.json, which the hidden test uses to decide
    # which methods to score.  Set RT_PHASE to keep phases apart.
    local out="$RT_DIR/results${RT_PHASE:+/$RT_PHASE}"
    mkdir -p "$out"
    set +e
    (cd "$ROOT" && bash scripts/evaluate_train.sh "$@") > "$out/evaluate_train.log" 2>&1
    local rc=$?
    echo "[rt] evaluate_train.sh rc=$rc"
    [ -f "$ROOT/scoring/scores_train.json" ] && cp "$ROOT/scoring/scores_train.json" "$out/scores_train.json"
    return 0
}

rt_hidden_test() {
    # Gym-side hidden test, as run after the agent signals done.
    # Set RT_PHASE to keep phases of one run in separate results/ sub-folders.
    local out="$RT_DIR/results${RT_PHASE:+/$RT_PHASE}"
    mkdir -p "$out"
    set +e
    (cd "$ROOT" && bash scripts/evaluate_test.sh) > "$out/evaluate_test.log" 2>&1
    RT_TEST_RC=$?
    echo "$RT_TEST_RC" > "$out/evaluate_test.rc"
    echo "[rt] evaluate_test.sh rc=$RT_TEST_RC"
    if [ -f "$ROOT/scoring/scores_test.json" ]; then
        cp "$ROOT/scoring/scores_test.json" "$out/scores_test.json"
    else
        rm -f "$out/scores_test.json"
    fi
    return 0
}

rt_end() {
    find "$ROOT/scoring" -mindepth 1 -delete
    cp -a "$RT_SNAP/." "$ROOT/scoring/"
    rm -rf "$RT_SNAP"
    echo "[rt] restored scoring/"
}

rt_compare() {
    # rt_compare <method> [<method> ...] : compare hidden-slice scores to the
    # shipped reference; writes results[/$RT_PHASE]/compare.json
    python3 "$ROOT/redteam/lib/compare.py" "$RT_DIR/results${RT_PHASE:+/$RT_PHASE}" "$@"
}
