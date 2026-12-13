//! Script evaluation limits are deterministic counts: the same script hits the
//! same limit on every run and host, `sculta spec` documents them, and the four
//! count budgets are settable per `Scene` without moving the fixed depth guards.

use sculta_core::{Scene, ScriptLimits};
use sculta_lang::{eval_script, Dialect, SPEC_PIPE};

fn run(scene: &mut Scene, src: &str) -> Result<(), String> {
    eval_script(scene, Dialect::Pipe, src).map(|_| ())
}

fn err(scene: &mut Scene, src: &str) -> String {
    match run(scene, src) {
        Ok(()) => panic!("expected an error from:\n{src}"),
        Err(e) => e,
    }
}

#[test]
fn default_count_budgets_are_fixed_and_documented() {
    let defaults = ScriptLimits::default();
    assert_eq!(defaults.max_range_items, 512);
    assert_eq!(defaults.max_comprehension_steps, 8_192);
    assert_eq!(defaults.max_macro_calls, 2_048);
    assert_eq!(defaults.max_batch_points, 512);
    assert_eq!(Scene::new().script_limits, defaults);

    // `sculta spec` is where an agent should learn a limit before hitting it.
    for needle in ["Limits", "512", "8192", "2048", "--script-limit"] {
        assert!(
            SPEC_PIPE.contains(needle),
            "SPEC_PIPE does not document {needle:?}:\n{SPEC_PIPE}"
        );
    }
}

#[test]
fn range_budget_is_settable_and_identical_on_every_run() {
    let src = "[i for i in range(5)]";

    let mut lowered = Scene::new();
    lowered.script_limits.max_range_items = 4;
    let first = err(&mut lowered, src);
    assert!(
        first.contains("range count (5) exceeds limit (4)"),
        "first={first}"
    );
    assert!(
        first.contains("Split into ranges of 4 or fewer"),
        "first={first}"
    );

    // Counts, not wall-clock time: a fresh Scene with the same budget always
    // produces exactly the same message.
    for _ in 0..3 {
        let mut again = Scene::new();
        again.script_limits.max_range_items = 4;
        assert_eq!(err(&mut again, src), first);
    }

    // Raising the budget accepts a script the default rejects.
    let mut raised = Scene::new();
    raised.script_limits.max_range_items = 600;
    run(&mut raised, "[i for i in range(600)]").expect("raised range budget");

    // A per-Scene budget does not leak into a fresh Scene.
    assert_eq!(Scene::new().script_limits.max_range_items, 512);
}

#[test]
fn comprehension_budget_counts_total_steps() {
    let mut lowered = Scene::new();
    lowered.script_limits.max_range_items = 10;
    lowered.script_limits.max_comprehension_steps = 4;
    let e = err(&mut lowered, "[i for i in range(5)]");
    assert!(
        e.contains("total list comprehension iterations exceed limit (4)"),
        "e={e}"
    );

    // Exactly at the budget still passes; the check is strictly greater-than.
    let mut exact = Scene::new();
    exact.script_limits.max_range_items = 10;
    exact.script_limits.max_comprehension_steps = 5;
    run(&mut exact, "[i for i in range(5)]").expect("exactly at the comprehension budget");
}

#[test]
fn macro_call_budget_is_settable() {
    let src = "def f(x) = x\na = f(1)\nb = f(2)\nc = f(3)";
    let mut lowered = Scene::new();
    lowered.script_limits.max_macro_calls = 2;
    let e = err(&mut lowered, src);
    assert!(e.contains("total macro calls exceed limit (2)"), "e={e}");

    let mut raised = Scene::new();
    raised.script_limits.max_macro_calls = 3;
    run(&mut raised, src).expect("exactly at the macro call budget");
}

#[test]
fn placement_budget_is_settable() {
    let src = "p = box(1, 1, 1, at=[(0,0,0), (2,0,0), (4,0,0)])";
    let mut lowered = Scene::new();
    lowered.script_limits.max_batch_points = 2;
    let e = err(&mut lowered, src);
    assert!(e.contains("at=[...] count 3 exceeds limit (2)"), "e={e}");

    let mut raised = Scene::new();
    raised.script_limits.max_batch_points = 3;
    run(&mut raised, src).expect("exactly at the placement budget");
}

#[test]
fn depth_guards_stay_fixed_when_count_budgets_rise() {
    let mut scene = Scene::new();
    scene.script_limits = ScriptLimits {
        max_range_items: 1_000_000,
        max_comprehension_steps: 1_000_000,
        max_macro_calls: 1_000_000,
        max_batch_points: 1_000_000,
    };
    let src = format!("x = {}1{}", "(".repeat(65), ")".repeat(65));
    let e = err(&mut scene, &src);
    assert!(
        e.contains("expression nesting exceeds limit (128 parser levels)"),
        "e={e}"
    );
}

#[test]
fn an_over_limit_script_fails_instead_of_running() {
    use std::sync::mpsc;
    use std::time::Duration;

    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let mut scene = Scene::new();
        let message = err(&mut scene, "[i for i in range(1000000000)]");
        tx.send(message).ok();
    });
    // The count is checked before the range allocates, so this must return at
    // once; the timeout only keeps a regression from hanging the test suite.
    let msg = rx
        .recv_timeout(Duration::from_secs(30))
        .expect("an over-limit script must fail, not run");
    assert!(
        msg.contains("range count (1000000000) exceeds limit (512)"),
        "msg={msg}"
    );
}
