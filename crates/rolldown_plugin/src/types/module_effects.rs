use std::sync::{
  Arc, Mutex, PoisonError,
  atomic::{AtomicBool, Ordering},
};

use arcstr::ArcStr;
use rolldown_common::{Log, LogLevel, ModuleIdx};
use rolldown_utils::dashmap::FxDashMap;
use rustc_hash::FxHashSet;

use super::module_cache_recorder::{
  ModuleCacheRecorder, RecordedAction, SharedModuleCacheRecorder,
};

pub type SharedModuleEffects = Arc<ModuleEffects>;
type ModuleActions = Vec<(ModuleIdx, Vec<RecordedAction>)>;

/// The files and the logs of each module, for the partial scans of `watch()`. Every watch build
/// starts with an empty file emitter, and reports the warnings of the whole graph. A partial scan
/// runs the hooks of the changed modules only, so the files of the other modules are emitted again
/// from here, and their logs are sent again.
///
/// `BundleFactory` owns it. A full build clears it.
///
/// See internal-docs/watch-mode/implementation.md ("Partial scans").
#[derive(Debug, Default)]
pub struct ModuleEffects {
  modules: FxDashMap<ModuleIdx, ModuleEntry>,
  /// The reference ids of the files that `buildStart` emitted in this build.
  build_start_files: Mutex<FxHashSet<ArcStr>>,
  /// True from the end of `buildStart` to the end of the last module task. Only what a hook does
  /// in this time belongs to a module. The other hooks run in every build.
  is_scanning_modules: AtomicBool,
  needs_full_scan: AtomicBool,
}

#[derive(Debug)]
struct ModuleEntry {
  recorder: SharedModuleCacheRecorder,
  /// Whether an entry reached the module in the last build. A module that left the graph keeps its
  /// record, because a later partial scan can reach it again without running its hooks.
  is_reached: bool,
  /// Whether the logs of the module were sent in this build.
  is_logged: bool,
}

impl ModuleEffects {
  pub fn clear(&self) {
    self.modules.clear();
    self.needs_full_scan.store(false, Ordering::Relaxed);
  }

  /// Replaces the record of the module by an empty one, for a module task that runs its hooks.
  pub fn start_module(&self, idx: ModuleIdx, module_id: ArcStr) -> SharedModuleCacheRecorder {
    let recorder = Arc::new(ModuleCacheRecorder::for_partial_scan(module_id));
    self.modules.insert(
      idx,
      ModuleEntry { recorder: Arc::clone(&recorder), is_reached: true, is_logged: true },
    );
    recorder
  }

  /// Adds the warnings that the module loader found in a module it scanned.
  pub fn record_warnings(&self, idx: ModuleIdx, logs: Vec<Log>) {
    if let Some(entry) = self.modules.get(&idx) {
      for log in logs {
        entry.recorder.record(RecordedAction::Log { level: LogLevel::Warn, log });
      }
    }
  }

  pub(crate) fn start_partial_scan(&self) {
    for mut entry in self.modules.iter_mut() {
      entry.is_logged = false;
    }
  }

  /// The logs of the reached modules that were not sent in this build, and marks them as sent.
  pub(crate) fn take_unsent_logs(&self) -> ModuleActions {
    let mut records = self.collect(|_, entry| entry.is_reached && !entry.is_logged);
    for mut entry in self.modules.iter_mut() {
      entry.is_logged = true;
    }
    for (_, actions) in &mut records {
      actions.retain(is_log);
    }
    records
  }

  pub fn set_build_start_files(&self, reference_ids: FxHashSet<ArcStr>) {
    *self.build_start_files.lock().unwrap_or_else(PoisonError::into_inner) = reference_ids;
  }

  pub(crate) fn is_build_start_file(&self, reference_id: &ArcStr) -> bool {
    self.build_start_files.lock().unwrap_or_else(PoisonError::into_inner).contains(reference_id)
  }

  pub fn set_scanning_modules(&self, is_scanning: bool) {
    self.is_scanning_modules.store(is_scanning, Ordering::Relaxed);
  }

  /// Makes the next build scan every module, when a hook did or read something that a partial scan
  /// cannot repeat or track. Does nothing for the hooks that every build runs.
  pub fn require_full_scan(&self, reason: impl FnOnce() -> String) {
    if self.is_scanning_modules.load(Ordering::Relaxed)
      && !self.needs_full_scan.swap(true, Ordering::Relaxed)
    {
      tracing::debug!(reason = reason(), "watch: the next build scans every module");
    }
  }

  pub fn needs_full_scan(&self) -> bool {
    self.needs_full_scan.load(Ordering::Relaxed)
  }

  /// Whether the last build reached the module.
  pub fn is_reached(&self, idx: ModuleIdx) -> bool {
    self.modules.get(&idx).is_some_and(|entry| entry.is_reached)
  }

  /// The records of the modules that the last build reached, except `changed`.
  pub(crate) fn reached_modules(&self, changed: &FxHashSet<ModuleIdx>) -> ModuleActions {
    self.collect(|idx, entry| entry.is_reached && !changed.contains(&idx))
  }

  /// Updates which modules the build reaches. Returns the records of the modules that left the
  /// graph, and of the modules that are in it again.
  pub(crate) fn update_reached(
    &self,
    is_reached: impl Fn(ModuleIdx) -> bool,
  ) -> (ModuleActions, ModuleActions) {
    let left = self.collect(|idx, entry| entry.is_reached && !is_reached(idx));
    let returned = self.collect(|idx, entry| !entry.is_reached && is_reached(idx));
    for mut entry in self.modules.iter_mut() {
      entry.is_reached = is_reached(*entry.key());
    }
    (left, returned)
  }

  /// The records that are not empty, sorted by module, so that emitted files get the same names in
  /// every build.
  fn collect(&self, filter: impl Fn(ModuleIdx, &ModuleEntry) -> bool) -> ModuleActions {
    let mut records = self
      .modules
      .iter()
      .filter(|entry| filter(*entry.key(), entry.value()))
      .filter_map(|entry| {
        let actions = entry.recorder.actions();
        (!actions.is_empty()).then(|| (*entry.key(), actions))
      })
      .collect::<Vec<_>>();
    records.sort_unstable_by_key(|(idx, _)| *idx);
    records
  }
}

pub fn is_log(action: &RecordedAction) -> bool {
  matches!(action, RecordedAction::Log { .. } | RecordedAction::JsLog { .. })
}
