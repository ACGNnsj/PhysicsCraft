//! Project-level Undo / Redo snapshot stack with frame-boundary edit coalescing.
//!
//! Because all model state lives inside [`Project`], maintaining a bounded stack
//! of cloned [`Project`] snapshots keeps undo/redo deterministic and immune to
//! missed manual push calls across settings panels, dialogs, and tree actions.

use crate::model::{Project, ResultsConfig};
use std::collections::VecDeque;

/// Default maximum number of undo steps retained in memory.
pub const MAX_UNDO_STEPS: usize = 50;

fn encode_snapshot(project: &Project, buf: &mut Vec<u8>) -> bool {
    buf.clear();
    serde_json::to_writer(buf, project).is_ok()
}

/// Returns `true` if two [`Project`] values have identical solver inputs
/// (differing only in display-only post-processing settings, wireframe overlay,
/// or project title). Used on Undo/Redo to preserve an already-computed
/// solution when reverting a purely visual change.
pub fn solver_inputs_equal(a: &Project, b: &Project) -> bool {
    fn normalized_bytes(p: &Project) -> Option<Vec<u8>> {
        let mut copy = p.clone();
        copy.name.clear();
        copy.results = ResultsConfig::default();
        copy.mesh.show_wireframe = false;
        serde_json::to_vec(&copy).ok()
    }
    match (normalized_bytes(a), normalized_bytes(b)) {
        (Some(ka), Some(kb)) => ka == kb,
        _ => false,
    }
}

/// Bounded Undo / Redo history for [`Project`] snapshots.
pub struct UndoHistory {
    baseline: Project,
    baseline_bytes: Vec<u8>,
    scratch_buf: Vec<u8>,
    undo_stack: VecDeque<Project>,
    redo_stack: Vec<Project>,
    max_steps: usize,
    uncommitted_dirty: bool,
}

impl UndoHistory {
    pub fn new(initial: &Project) -> Self {
        Self::with_max_steps(initial, MAX_UNDO_STEPS)
    }

    pub fn with_max_steps(initial: &Project, max_steps: usize) -> Self {
        let mut baseline_bytes = Vec::with_capacity(4096);
        let _ = encode_snapshot(initial, &mut baseline_bytes);
        Self {
            baseline: initial.clone(),
            baseline_bytes,
            scratch_buf: Vec::with_capacity(4096),
            undo_stack: VecDeque::new(),
            redo_stack: Vec::new(),
            max_steps: max_steps.max(1),
            uncommitted_dirty: false,
        }
    }

    /// Clear all history and anchor on a freshly loaded/created project.
    pub fn reset(&mut self, project: &Project) {
        self.baseline = project.clone();
        let _ = encode_snapshot(project, &mut self.baseline_bytes);
        self.undo_stack.clear();
        self.redo_stack.clear();
        self.uncommitted_dirty = false;
    }

    /// Apply a system-driven mutation (such as transient playback case ticks,
    /// PNG frame export stepping, or post-solve display switches) to both the
    /// live `current` project and the history `baseline`, preserving any
    /// unrelated uncommitted user edits without polluting the undo stack.
    pub fn apply_system_mutation(
        &mut self,
        current: &mut Project,
        mut mutate: impl FnMut(&mut Project),
    ) {
        mutate(current);
        mutate(&mut self.baseline);
        let _ = encode_snapshot(&self.baseline, &mut self.baseline_bytes);
        self.uncommitted_dirty =
            encode_snapshot(current, &mut self.scratch_buf) && self.scratch_buf != self.baseline_bytes;
    }

    /// Re-align `baseline` immediately after restoring a snapshot when
    /// `recompute_model` normalizes derived fields (e.g. domain conditions).
    pub fn absorb_restored(&mut self, project: &Project) {
        self.baseline = project.clone();
        let _ = encode_snapshot(project, &mut self.baseline_bytes);
        self.uncommitted_dirty = false;
    }

    /// Synchronize history at the end of a UI frame.
    ///
    /// When `editing_active` is true (e.g. user is actively dragging a widget or
    /// typing in a text field), mutations are coalesced until the gesture ends
    /// while still flagging `uncommitted_dirty` so Undo remains immediately
    /// available.
    pub fn sync_frame(&mut self, current: &Project, editing_active: bool) -> bool {
        if editing_active {
            self.uncommitted_dirty = encode_snapshot(current, &mut self.scratch_buf)
                && self.scratch_buf != self.baseline_bytes;
            false
        } else {
            self.commit_if_changed(current)
        }
    }

    /// Commit `current` as a new history point if it differs from the baseline.
    pub fn commit_if_changed(&mut self, current: &Project) -> bool {
        if !encode_snapshot(current, &mut self.scratch_buf) {
            return false;
        }
        if self.scratch_buf == self.baseline_bytes {
            self.uncommitted_dirty = false;
            return false;
        }
        let prev = std::mem::replace(&mut self.baseline, current.clone());
        self.undo_stack.push_back(prev);
        while self.undo_stack.len() > self.max_steps {
            self.undo_stack.pop_front();
        }
        self.redo_stack.clear();
        std::mem::swap(&mut self.baseline_bytes, &mut self.scratch_buf);
        self.uncommitted_dirty = false;
        true
    }

    pub fn undo_count(&self) -> usize {
        self.undo_stack
            .len()
            .saturating_add(usize::from(self.uncommitted_dirty))
            .min(self.max_steps)
    }

    pub fn redo_count(&self) -> usize {
        if self.uncommitted_dirty {
            0
        } else {
            self.redo_stack.len()
        }
    }

    pub fn can_undo(&self) -> bool {
        self.undo_count() > 0
    }

    pub fn can_redo(&self) -> bool {
        self.redo_count() > 0
    }

    /// Step backward one snapshot. If `current` contains uncommitted in-flight
    /// edits, reverts those edits back to `baseline` first and preserves them
    /// on the redo stack (trimming the oldest undo entry if already at capacity
    /// so total depth never exceeds `max_steps`).
    pub fn undo(&mut self, current: &Project) -> Option<Project> {
        let has_uncommitted = encode_snapshot(current, &mut self.scratch_buf)
            && self.scratch_buf != self.baseline_bytes;
        if has_uncommitted {
            // An uncommitted edit starts a new branch off `baseline`, so any
            // previously undone future states are superseded.
            self.redo_stack.clear();
            self.redo_stack.push(current.clone());
            // Keep total undo+redo depth bounded by `max_steps` so a subsequent
            // full undo chain never evicts this newest redo state.
            while self.undo_stack.len() >= self.max_steps {
                self.undo_stack.pop_front();
            }
            self.uncommitted_dirty = false;
            return Some(self.baseline.clone());
        }
        let prev = self.undo_stack.pop_back()?;
        let displaced = std::mem::replace(&mut self.baseline, prev.clone());
        self.redo_stack.push(displaced);
        if self.redo_stack.len() > self.max_steps {
            self.redo_stack.remove(0);
        }
        let _ = encode_snapshot(&self.baseline, &mut self.baseline_bytes);
        self.uncommitted_dirty = false;
        Some(prev)
    }

    /// Step forward one snapshot. Returns `None` if an uncommitted edit has
    /// diverged from `baseline` or the redo stack is empty.
    pub fn redo(&mut self, current: &Project) -> Option<Project> {
        let has_uncommitted = encode_snapshot(current, &mut self.scratch_buf)
            && self.scratch_buf != self.baseline_bytes;
        if has_uncommitted {
            self.redo_stack.clear();
            self.uncommitted_dirty = true;
            return None;
        }
        let next = self.redo_stack.pop()?;
        let displaced = std::mem::replace(&mut self.baseline, next.clone());
        self.undo_stack.push_back(displaced);
        while self.undo_stack.len() > self.max_steps {
            self.undo_stack.pop_front();
        }
        let _ = encode_snapshot(&self.baseline, &mut self.baseline_bytes);
        self.uncommitted_dirty = false;
        Some(next)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{ColormapKind, GeometryFeature, Parameter};

    #[test]
    fn undo_redo_roundtrip_and_branch_clear() {
        let mut p = Project::blank();
        let mut h = UndoHistory::new(&p);
        assert!(!h.can_undo());
        assert!(!h.can_redo());

        // No-op commit should not push.
        assert!(!h.commit_if_changed(&p));
        assert_eq!(h.undo_count(), 0);

        // Step 1: rename project.
        p.name = "Step1".into();
        assert!(h.commit_if_changed(&p));
        assert_eq!(h.undo_count(), 1);

        // Step 2: add parameter & geometry feature.
        p.parameters.push(Parameter {
            name: "T_hot".into(),
            expression: "400".into(),
            description: "热端温度".into(),
        });
        let feat_count_before = p.geometry.len();
        p.geometry
            .push(GeometryFeature::box_feature("块 2", "0.02", "0.02", "0.02", 0));
        assert!(h.commit_if_changed(&p));
        assert_eq!(h.undo_count(), 2);

        // Undo Step 2.
        p = h.undo(&p).expect("should undo step 2");
        assert_eq!(p.name, "Step1");
        assert_eq!(p.geometry.len(), feat_count_before);
        assert!(h.can_redo());
        assert_eq!(h.undo_count(), 1);
        assert_eq!(h.redo_count(), 1);

        // Undo Step 1.
        p = h.undo(&p).expect("should undo step 1");
        assert_ne!(p.name, "Step1");
        assert!(!h.can_undo());
        assert_eq!(h.redo_count(), 2);

        // Redo Step 1.
        p = h.redo(&p).expect("should redo step 1");
        assert_eq!(p.name, "Step1");
        assert_eq!(h.undo_count(), 1);
        assert_eq!(h.redo_count(), 1);

        // New edit branches history and clears redo stack.
        p.name = "Branched".into();
        assert!(h.commit_if_changed(&p));
        assert!(!h.can_redo());
        assert_eq!(h.redo_count(), 0);
        assert_eq!(h.undo_count(), 2);
    }

    #[test]
    fn undo_stack_respects_max_steps_limit_including_uncommitted_draft() {
        let mut p = Project::blank();
        let mut h = UndoHistory::with_max_steps(&p, 50);

        for i in 1..=65 {
            p.name = format!("Rev {i}");
            assert!(h.commit_if_changed(&p));
        }
        assert_eq!(h.undo_count(), 50);

        // Start an uncommitted draft at full capacity: undo_count stays capped
        // at 50 and a full undo+redo roundtrip must preserve the newest draft.
        p.name = "Draft66".into();
        assert!(!h.sync_frame(&p, true));
        assert_eq!(h.undo_count(), 50);

        p = h.undo(&p).expect("undo draft 66");
        assert_eq!(p.name, "Rev 65");
        assert_eq!(h.undo_count(), 49);
        assert_eq!(h.redo_count(), 1);

        for expected in (16..65).rev() {
            p = h.undo(&p).expect("retained step should undo");
            assert_eq!(p.name, format!("Rev {expected}"));
        }
        assert!(!h.can_undo());
        assert_eq!(h.redo_count(), 50);

        // Redo all 50 steps back to Draft66 without losing the newest edit.
        for expected in 17..=65 {
            p = h.redo(&p).expect("retained step should redo");
            assert_eq!(p.name, format!("Rev {expected}"));
        }
        p = h.redo(&p).expect("final redo should recover Draft66");
        assert_eq!(p.name, "Draft66");
        assert!(!h.can_redo());
    }

    #[test]
    fn sync_frame_coalesces_active_edits_and_supports_direct_undo() {
        let mut p = Project::blank();
        let original_name = p.name.clone();
        let mut h = UndoHistory::new(&p);

        // Simulate typing multiple characters while text field is focused.
        for draft in ["A", "AB", "ABC"] {
            p.name = draft.into();
            assert!(!h.sync_frame(&p, true));
            assert!(h.can_undo(), "uncommitted edit should enable Undo");
            assert_eq!(h.undo_count(), 1);
        }

        // Clicking Undo directly reverts the uncommitted edit back to baseline.
        p = h.undo(&p).expect("direct undo should revert uncommitted edit");
        assert_eq!(p.name, original_name);
        assert!(!h.can_undo());
        assert!(h.can_redo());

        // Redo restores the full "ABC" edit in one step.
        p = h.redo(&p).expect("redo should restore coalesced edit");
        assert_eq!(p.name, "ABC");
        assert_eq!(h.undo_count(), 1);
        assert!(!h.can_redo());

        // Undo back to baseline, then start a new uncommitted edit "XYZ" and
        // undo directly: stale redo branch "ABC" must be cleared.
        p = h.undo(&p).expect("undo back to baseline");
        assert_eq!(h.redo_count(), 1);
        p.name = "XYZ".into();
        assert!(!h.sync_frame(&p, true));
        assert!(!h.can_redo());
        p = h.undo(&p).expect("undo uncommitted branch");
        assert_eq!(p.name, original_name);
        assert_eq!(h.redo_count(), 1);
        p = h.redo(&p).expect("redo should restore XYZ only");
        assert_eq!(p.name, "XYZ");
        assert!(!h.can_redo());
    }

    #[test]
    fn apply_system_mutation_preserves_uncommitted_user_edits() {
        let mut p = Project::blank();
        let original_offset = p.results.clip_offset;
        let mut h = UndoHistory::new(&p);

        // User starts dragging clip_offset while transient playback is active.
        p.results.clip_offset = 0.75;
        assert!(!h.sync_frame(&p, true));
        assert!(h.can_undo());

        // System tick advances active_case without swallowing clip_offset.
        h.apply_system_mutation(&mut p, |proj| proj.results.set_legacy_case(4));
        assert_eq!(p.results.active_case, 4);
        assert!(h.can_undo(), "uncommitted user edit must survive system tick");

        // Releasing pointer commits the user edit cleanly.
        assert!(h.sync_frame(&p, false));
        assert_eq!(h.undo_count(), 1);

        // Undoing restores original clip_offset while keeping system case 4.
        p = h.undo(&p).expect("undo should restore original clip_offset");
        assert!((p.results.clip_offset - original_offset).abs() < 1e-12);
        assert_eq!(p.results.active_case, 4);

        // Reset clears all history.
        let fresh = Project::demo();
        h.reset(&fresh);
        assert!(!h.can_undo());
        assert!(!h.can_redo());
    }

    #[test]
    fn solver_inputs_equal_distinguishes_visual_vs_model_changes() {
        let base = Project::demo();
        let mut visual = base.clone();
        visual.results.colormap = ColormapKind::Viridis;
        visual.results.clip_offset = 0.3;
        visual.mesh.show_wireframe = !visual.mesh.show_wireframe;
        assert!(
            solver_inputs_equal(&base, &visual),
            "display-only changes must preserve existing solution"
        );

        let mut model_changed = base.clone();
        model_changed.parameters[0].expression = "0.25".into();
        assert!(
            !solver_inputs_equal(&base, &model_changed),
            "parameter change must invalidate existing solution"
        );
    }
}
