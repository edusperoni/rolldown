use std::{path::Path, sync::Arc};

use arcstr::ArcStr;
use rolldown_common::{BundleMode, Module, RUNTIME_MODULE_ID, ScanMode, WatcherChangeKind};
use rolldown_utils::url::clean_url;
use rustc_hash::FxHashSet;
use sugar_path::SugarPath as _;

use super::Bundler;

impl Bundler {
  /// Lets later builds of `watch()` scan only the changed modules. Returns whether they can.
  ///
  /// The persistent cache already reuses the unchanged modules of a full scan, and the dev engine
  /// has its own partial scans.
  pub fn enable_watch_partial_scans(&mut self) -> bool {
    let options = &self.bundle_factory.options;
    let is_enabled = options.experimental.is_incremental_build_enabled()
      && !options.is_dev_mode_enabled()
      && self.bundle_factory.persistent_cache.is_none();
    if is_enabled {
      self.bundle_factory.plugin_driver_factory.module_effects = Some(Arc::default());
    }
    is_enabled
  }

  /// Clears what the last build left for a rebuild after `changes`, and returns how to do the
  /// rebuild. `changes` is `None` when the rebuild must scan every module.
  pub fn prepare_watch_rebuild<'a>(
    &self,
    changes: Option<impl Iterator<Item = (&'a str, WatcherChangeKind)>>,
  ) -> (BundleMode, ScanMode<ArcStr>) {
    let partial_scan_ids = changes.and_then(|changes| self.partial_scan_ids(changes));
    if let Some(last_bundle_handle) = &self.last_bundle_handle {
      if partial_scan_ids.is_some() {
        last_bundle_handle.clear_for_next_partial_build();
      } else {
        last_bundle_handle.clear_for_next_build();
      }
    }
    match partial_scan_ids {
      Some(ids) => (BundleMode::IncrementalBuild, ScanMode::Partial(ids)),
      None if self.bundle_factory.plugin_driver_factory.module_effects.is_some() => {
        (BundleMode::IncrementalFullBuild, ScanMode::Full)
      }
      None => (BundleMode::FullBuild, ScanMode::Full),
    }
  }

  /// The ids of the modules that the changes affect: the modules of the changed files, and the
  /// modules with a `load` or `transform` hook that watches one of them. Also the modules that are
  /// not files. `None` when a change can affect other modules too.
  fn partial_scan_ids<'a>(
    &self,
    changes: impl Iterator<Item = (&'a str, WatcherChangeKind)>,
  ) -> Option<Vec<ArcStr>> {
    let module_effects = self.bundle_factory.plugin_driver_factory.module_effects.as_ref()?;
    // The loader turns an emitted chunk into an entry during the scan, so its emit cannot be
    // repeated for a module that is not scanned.
    if module_effects.needs_full_scan() || self.file_emitter.has_emitted_chunks() {
      return None;
    }
    let modules = &self.cache.snapshot()?.module_table.modules;
    let transform_dependencies =
      &self.last_bundle_handle.as_ref()?.plugin_driver.transform_dependencies;

    let mut ids = FxHashSet::default();
    for (file, kind) in changes {
      // A new or a deleted file can change what an import of any module resolves to.
      if kind != WatcherChangeKind::Update {
        return None;
      }
      let path = Path::new(file);
      if is_config_file(path) {
        return None;
      }
      let file = path.to_slash();
      let mut is_known = false;
      for (idx, module) in modules.iter_enumerated() {
        let is_affected = clean_url(module.id().raw_id()).to_slash() == file
          || transform_dependencies.get(&idx).is_some_and(|dependencies| {
            path.ancestors().any(|ancestor| dependencies.contains(ancestor))
          });
        if is_affected {
          let Module::Normal(module) = module else {
            return None;
          };
          // A build from scratch does not load the file of a module that left the graph.
          if !module_effects.is_reached(idx) {
            return None;
          }
          is_known = true;
          ids.insert(module.id.as_arc_str().clone());
        }
      }
      if !is_known {
        return None;
      }
    }
    if ids.is_empty() {
      return None;
    }

    // The code of a module that is not a file comes from the state of a plugin, and Rolldown cannot
    // tell when that changes. The persistent cache saves no result for such a module either.
    let virtual_ids = modules.iter_enumerated().filter_map(|(idx, module)| {
      let id = &module.as_normal()?.id;
      let is_scanned = id.as_path().is_none()
        && *id != RUNTIME_MODULE_ID
        && !id.is_empty_module()
        && module_effects.is_reached(idx);
      is_scanned.then(|| id.as_arc_str().clone())
    });
    ids.extend(virtual_ids);
    Some(ids.into_iter().collect())
  }
}

/// The resolver and the transformer read these files too.
fn is_config_file(path: &Path) -> bool {
  path.file_name().and_then(|name| name.to_str()).is_some_and(|name| {
    name == "package.json" || (name.starts_with("tsconfig") && name.ends_with(".json"))
  })
}
