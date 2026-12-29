//! Project-level Undo / Redo snapshot stack with frame-boundary edit coalescing.
//!
//! Because all model state lives inside [`Project`], maintaining a bounded stack
//! of cloned [`Project`] snapshots keeps undo/redo deterministic and immune to
//! missed manual push calls across settings panels, dialogs, and tree actions.

use crate::model::Project;
use std::collections::VecDeque;

/// Default maximum number of undo steps retained in memory.
pub const MAX_UNDO_STEPS: usize = 50;

fn snapshot_key(project: &Project) -> String {
    serde_json::to_string(project).unwrap_or_default()
}

/// Bounded Undo / Redo history for [`Project`] snapshots.
pub struct UndoHistory {
    baseline: Project,
    baseline_json: String,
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
        Self {
            baseline: initial.clone(),
            baseline_json: snapshot_key(initial),
            undo_stack: VecDeque::new(),
            redo_stack: Vec::new(),
            max_steps: max_steps.max(1),
            uncommitted_dirty: false,
        }
    }

    /// Clear all history and anchor on a freshly loaded/created project.
    pub fn reset(&mut self, project: &Project) {
        self.baseline = project.clone();
        self.baseline_json = snapshot_key(project);
        self.undo_stack.clear();
        self.redo_stack.clear();
        self.uncommitted_dirty = false;
    }

    /// Silently absorb system-side mutations (e.g. transient playback ticks or
    /// post-solve display mode updates) into the current baseline without
    /// pushing an undo entry.
    pub fn absorb(&mut self, project: &Project) {
        self.baseline = project.clone();
        self.baseline_json = snapshot_key(project);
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
            self.uncommitted_dirty = snapshot_key(current) != self.baseline_json;
            false
        } else {
            self.commit_if_changed(current)
        }
    }

    /// Commit `current` as a new history point if it differs from the baseline.
    pub fn commit_if_changed(&mut self, current: &Project) -> bool {
        let cur_json = snapshot_key(current);
        if cur_json == self.baseline_json {
            self.uncommitted_dirty = false;
            return false;
        }
        let prev = std::mem::replace(&mut self.baseline, current.clone());
        self.undo_stack.push_back(prev);
        while self.undo_stack.len() > self.max_steps {
            self.undo_stack.pop_front();
        }
        self.redo_stack.clear();
        self.baseline_json = cur_json;
        self.uncommitted_dirty = false;
        true
    }

    pub fn undo_count(&self) -> usize {
        self.undo_stack.len() + usize::from(self.uncommitted_dirty)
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
    /// on the redo stack.
    pub fn undo(&mut self, current: &Project) -> Option<Project> {
        let cur_json = snapshot_key(current);
        if cur_json != self.baseline_json {
            // An uncommitted edit starts a new branch off `baseline`, so any
            // previously undone future states are superseded.
            self.redo_stack.clear();
            self.redo_stack.push(current.clone());
            self.uncommitted_dirty = false;
            return Some(self.baseline.clone());
        }
        let prev = self.undo_stack.pop_back()?;
        let displaced = std::mem::replace(&mut self.baseline, prev.clone());
        self.redo_stack.push(displaced);
        if self.redo_stack.len() > self.max_steps {
            self.redo_stack.remove(0);
        }
        self.baseline_json = snapshot_key(&self.baseline);
        self.uncommitted_dirty = false;
        Some(prev)
    }

    /// Step forward one snapshot. Returns `None` if an uncommitted edit has
    /// diverged from `baseline` or the redo stack is empty.
    pub fn redo(&mut self, current: &Project) -> Option<Project> {
        if snapshot_key(current) != self.baseline_json {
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
        self.baseline_json = snapshot_key(&self.baseline);
        self.uncommitted_dirty = false;
        Some(next)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{GeometryFeature, Parameter};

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

        // Step 2: add parameter & delete/add geometry feature.
        p.parameters.push(Parameter {
            name: "T_hot".into(),
            expression: "400".into(),
            description: "热端温度".into(),
        });
        let feat_count_before = p.geometry.len();
        p.geometry.push(GeometryFeature::box_feature("块 2", "0.02", "0.02", "0.02", 0));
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
    fn undo_stack_respects_max_steps_limit() {
        let mut p = Project::blank();
        let mut h = UndoHistory::with_max_steps(&p, 50);

        for i in 1..=65 {
            p.name = format!("Rev {i}");
            assert!(h.commit_if_changed(&p));
        }
        assert_eq!(h.undo_count(), 50);

        // Undo all 50 steps: oldest retained state should be "Rev 15" (65 - 50).
        for expected in (15..65).rev() {
            p = h.undo(&p).expect("retained step should undo");
            assert_eq!(p.name, format!("Rev {expected}"));
        }
        assert!(!h.can_undo());
        assert!(h.undo(&p).is_none());
        assert_eq!(h.redo_count(), 50);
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
    fn absorb_and_reset_do_not_pollute_history() {
        let mut p = Project::blank();
        let mut h = UndoHistory::new(&p);

        p.name = "Edited".into();
        assert!(h.commit_if_changed(&p));
        assert_eq!(h.undo_count(), 1);

        // System-side mutation absorbed silently.
        p.results.active_case = 3;
        h.absorb(&p);
        assert_eq!(h.undo_count(), 1);
        assert!(!h.commit_if_changed(&p));

        // Reset clears all history.
        let fresh = Project::demo();
        h.reset(&fresh);
        assert!(!h.can_undo());
        assert!(!h.can_redo());
    }
}
