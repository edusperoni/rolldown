mod build_hooks;
mod hook_orders;
mod output_hooks;
mod plugin_driver_factory;
mod watch_hooks;

pub use plugin_driver_factory::PluginDriverFactory;

use std::{
  ops::Deref,
  sync::{Arc, Mutex},
};

use anyhow::Context;
use arcstr::ArcStr;
use dashmap::DashMap;
use event_listener::Event;
use rolldown_common::{
  ModuleId, ModuleIdx, ModuleInfo, ModuleInfoSideEffects, ModuleLoaderMsg,
  NormalizedBundlerOptions, PluginIdx, SharedFileEmitter, SharedModuleInfoDashMap,
  SharedModuleSideEffectsOverrides, WatchPath,
  side_effects::{DeterminedSideEffects, HookSideEffects},
};
use rolldown_resolver::Resolver;
use rolldown_utils::IndexBitSet;
use rustc_hash::FxHashSet;

use crate::{
  __inner::SharedPluginable,
  HookFilterArgs, PluginContext, PluginHookMeta, Pluginable,
  plugin_driver::hook_orders::PluginHookOrders,
  type_aliases::{IndexPluginContext, IndexPluginable},
  types::{
    build_timings::BuildTimings,
    module_cache_recorder::RecordedAction,
    module_effects::{SharedModuleEffects, is_log},
    module_meta_store::SharedModuleMetaStore,
    watch_files::WatchFiles,
  },
};

pub type SharedPluginDriver = Arc<PluginDriver>;

/// `PluginContext::{info,warn,debug}` are sync but the user's `onLog` callback
/// is async, so each call spawns a detached task. The join handles are kept here
/// so the build can await them at a barrier and report errors the callback produced
pub type SharedLogHookTasks =
  Arc<Mutex<Vec<rolldown_utils::futures::JoinHandle<anyhow::Result<()>>>>>;

/// The driver skips a call that the plugin's own hook filter rejects before it logs the call, so
/// the hook log holds only calls that ran. JS plugin hooks rely on this and do not check their
/// filter again. See internal-docs/devtools/implementation.md.
#[inline]
fn skipped_by_hook_filter(
  plugin: &Pluginable,
  ctx: &PluginContext,
  args: HookFilterArgs<'_>,
) -> bool {
  !plugin.call_hook_filter_matches(ctx, args)
}

pub struct PluginDriver {
  plugins: IndexPluginable,
  contexts: IndexPluginContext,
  hook_orders: PluginHookOrders,
  pub(crate) should_skip_user_plugins_for_lazy_proxy_modules: bool,
  pub(crate) lazy_compilation_plugin_idx: Option<PluginIdx>,
  pub file_emitter: SharedFileEmitter,
  /// The resolver that the plugin contexts share.
  pub resolver: Arc<Resolver>,
  pub watch_files: Arc<WatchFiles>,
  pub module_infos: SharedModuleInfoDashMap,
  pub module_side_effects_overrides: SharedModuleSideEffectsOverrides,
  /// Module dependencies tracked during load/transform hooks for HMR invalidation
  pub transform_dependencies: Arc<DashMap<ModuleIdx, FxHashSet<WatchPath>>>,
  context_load_completion_manager: ContextLoadCompletionManager,
  pub(crate) tx: Arc<Mutex<Option<futures::channel::mpsc::UnboundedSender<ModuleLoaderMsg>>>>,
  /// Shared, so the binding can keep the clocks of every build until the bundler closes
  /// without keeping the driver of every build.
  pub build_timings: Arc<BuildTimings>,
  /// Pending `onLog` callback tasks spawned by `PluginContext::{info,warn,debug}`.
  pub(crate) log_hook_tasks: SharedLogHookTasks,
  pub(crate) cacheable_hooks: CacheableHooks,
  pub module_effects: Option<SharedModuleEffects>,
  /// The meta of Rust plugins. `BundleFactory` owns it, so it lives across builds.
  pub(crate) module_meta: SharedModuleMetaStore,
  /// The number of this build in `module_meta`.
  pub(crate) module_meta_build: u64,
}

/// For each hook, the plugins whose result the persistent cache may reuse.
#[derive(Debug)]
pub struct CacheableHooks {
  pub resolve_id: IndexBitSet<PluginIdx>,
  pub resolve_dynamic_import: IndexBitSet<PluginIdx>,
  pub load: IndexBitSet<PluginIdx>,
  pub transform: IndexBitSet<PluginIdx>,
}

impl CacheableHooks {
  pub fn new(plugins: &IndexPluginable, options: &NormalizedBundlerOptions) -> Self {
    let assumed = options
      .experimental
      .cache
      .as_ref()
      .and_then(|cache| cache.assume_cacheable_hooks)
      .unwrap_or_default();
    let collect = |meta_of: &dyn Fn(&SharedPluginable) -> Option<PluginHookMeta>,
                   assumed: Option<bool>| {
      let mut set = IndexBitSet::new(plugins.len());
      for (idx, plugin) in plugins.iter_enumerated() {
        let cache = meta_of(plugin).and_then(|meta| meta.cache);
        if cache.unwrap_or(assumed.unwrap_or(false)) {
          set.set_bit(idx);
        }
      }
      set
    };
    Self {
      resolve_id: collect(&|p| p.call_resolve_id_meta(), assumed.resolve_id),
      resolve_dynamic_import: collect(
        &|p| p.call_resolve_dynamic_import_meta(),
        assumed.resolve_id,
      ),
      load: collect(&|p| p.call_load_meta(), assumed.load),
      transform: collect(&|p| p.call_transform_meta(), assumed.transform),
    }
  }
}

impl PluginDriver {
  pub fn clear(&self) {
    self.watch_files.clear();
    if !self.module_infos.is_empty() {
      self.module_infos.clear();
    }
    self.module_side_effects_overrides.clear();
    // Note: transform_dependencies is NOT cleared here - it's preserved across incremental builds
    // by BundleFactory which manages its lifecycle (reset on full builds only)
    // `module_meta` is not cleared either: it lives as long as the bundler.
    self.context_load_completion_manager.clear();
    self.file_emitter.clear();
    // A task left over from the previous build must not fail the next one.
    self.log_hook_tasks.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clear();
  }

  /// Await all pending `onLog` callback tasks and return the errors they produced.
  /// Drains the collector, so it is safe to call more than once
  pub async fn await_log_hook_tasks(&self) -> Vec<anyhow::Error> {
    let handles = {
      let mut guard = self.log_hook_tasks.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
      std::mem::take(&mut *guard)
    };
    let mut errors = Vec::new();
    for handle in handles {
      match handle.await {
        Ok(Ok(())) => {}
        Ok(Err(err)) => errors.push(err),
        Err(join_err) => errors.push(anyhow::anyhow!("`onLog` hook task failed: {join_err}")),
      }
    }
    errors
  }

  pub fn set_module_info(&self, module_id: &ModuleId, module_info: Arc<ModuleInfo>) {
    self.module_infos.insert(module_id.as_arc_str().into(), module_info);
  }

  pub fn module_info_side_effects(&self, module_id: &ModuleId) -> Option<ModuleInfoSideEffects> {
    self.module_infos.get(module_id.as_str()).and_then(|info| info.side_effects)
  }

  /// Shows `side_effects`, or the value without hooks when it is `None`. Does nothing when the
  /// module has no info yet.
  pub fn set_module_info_side_effects(
    &self,
    module_id: &ModuleId,
    side_effects: Option<DeterminedSideEffects>,
  ) {
    let Some(old) = self.module_infos.get(module_id.as_str()).map(|info| Arc::clone(info.value()))
    else {
      return;
    };
    let Some(old_side_effects) = old.side_effects else {
      return;
    };
    let mut info = ModuleInfo::clone(&old);
    info.side_effects = Some(ModuleInfoSideEffects { decided: side_effects, ..old_side_effects });
    self.set_module_info(module_id, Arc::new(info));
  }

  /// A `load` or `transform` hook of `module_id` returned `side_effects`, and the hook value
  /// before it was `previous`. The new value replaces a value that a plugin wrote, and the next
  /// hooks of the module see it.
  pub fn set_hook_side_effects(
    &self,
    module_id: &ModuleId,
    previous: Option<HookSideEffects>,
    side_effects: HookSideEffects,
  ) {
    self.module_side_effects_overrides.remove_written(module_id.as_str());
    if previous != Some(side_effects) {
      self.set_module_info_side_effects(module_id, Some(side_effects.declared()));
    }
  }

  pub fn set_context_load_modules_tx(
    &self,
    tx: Option<futures::channel::mpsc::UnboundedSender<ModuleLoaderMsg>>,
  ) -> anyhow::Result<()> {
    *self.tx.lock().ok().context("Failed to acquire PluginDriver tx lock")? = tx;
    Ok(())
  }

  pub fn mark_context_load_progress(&self, module_id: ModuleId, progress: ContextLoadProgress) {
    self.context_load_completion_manager.advance(module_id, progress);
  }

  pub fn invalidate_context_load_module(&self, module_id: &ModuleId) {
    self.context_load_completion_manager.invalidate(module_id);
  }

  /// Without `resolve_dependencies`, this returns once the module is parsed, as in Rollup.
  /// Waiting for the imports too would deadlock a `resolveId` hook that awaits `this.load`
  /// in an import cycle.
  pub async fn wait_for_module_load_completion(&self, specifier: &str, resolve_dependencies: bool) {
    let progress = if resolve_dependencies {
      ContextLoadProgress::Completed
    } else {
      ContextLoadProgress::Parsed
    };
    self.context_load_completion_manager.wait_for(specifier.into(), progress).await;
  }

  pub fn iter_plugin_with_context_by_order<'me>(
    &'me self,
    ordered_plugins: &'me [PluginIdx],
  ) -> impl ExactSizeIterator<Item = (PluginIdx, &'me SharedPluginable, &'me PluginContext)> + 'me
  {
    ordered_plugins.iter().copied().map(move |idx| {
      let plugin = &self.plugins[idx];
      let context = &self.contexts[idx];
      (idx, plugin, context)
    })
  }

  pub fn plugins(&self) -> &IndexPluginable {
    &self.plugins
  }

  /// Does the actions that the persistent cache recorded for a module again, when it reuses the
  /// saved result of the module instead of running its hooks.
  pub async fn replay_cache_actions(
    &self,
    module_idx: ModuleIdx,
    actions: Vec<RecordedAction>,
  ) -> anyhow::Result<()> {
    // Recorded actions come from plugin contexts, so a plugin exists. Which one does not matter:
    // the recorded values already hold everything that depends on the plugin.
    let Some(PluginContext::Native(ctx)) = self.contexts.iter().next() else {
      return Ok(());
    };
    for action in actions {
      match action {
        RecordedAction::WatchFile(path) => {
          self.watch_files.insert(path);
        }
        RecordedAction::TransformDependency(path) => {
          self
            .add_transform_dependency(module_idx, WatchPath::new(path.as_str(), &ctx.options.cwd));
        }
        RecordedAction::EmitFile { file, fn_asset_filename, fn_sanitized_file_name } => {
          ctx.emit_file(file, fn_asset_filename, fn_sanitized_file_name)?;
        }
        RecordedAction::EmitChunk(chunk) => {
          ctx.emit_chunk(chunk)?;
        }
        RecordedAction::EmitPrebuiltChunk(chunk) => {
          ctx.emit_prebuilt_chunk(chunk);
        }
        RecordedAction::AssociateModuleWithFileRef { module_id, reference_id } => {
          ctx.associate_module_with_file_ref(&module_id, &reference_id);
        }
        RecordedAction::Log { level, log } => {
          // As in `NativePluginContextImpl::log`: the build awaits the result at a barrier.
          if let Some(on_log) = &ctx.options.on_log {
            let handle = rolldown_utils::futures::spawn(on_log.call(level, log));
            self
              .log_hook_tasks
              .lock()
              .unwrap_or_else(std::sync::PoisonError::into_inner)
              .push(handle);
          }
        }
        RecordedAction::JsLog { level, json } => {
          if let Some(on_log) = &ctx.options.on_log {
            on_log
              .call(level, rolldown_common::Log { js_log_json: Some(json), ..Default::default() })
              .await?;
          }
        }
        RecordedAction::RustModuleMeta { module_id, key, value } => {
          self.module_meta.set(&module_id, &key, value, self.module_meta_build);
        }
      }
    }
    Ok(())
  }

  /// Emits the files of the modules that a partial scan does not scan, except `changed`. This is
  /// done after `buildStart` and before the scan: a hook of a changed module can ask for the name
  /// of such a file, and the files of unchanged modules keep their names.
  pub async fn replay_module_effects(&self, changed: &FxHashSet<ModuleIdx>) -> anyhow::Result<()> {
    let Some(module_effects) = &self.module_effects else {
      return Ok(());
    };
    module_effects.start_partial_scan();
    module_effects.set_build_start_files(self.file_emitter.reference_ids());
    for (idx, mut actions) in module_effects.reached_modules(changed) {
      actions.retain(|action| {
        !is_log(action) && !matches!(action, RecordedAction::RustModuleMeta { .. })
      });
      self.replay_cache_actions(idx, actions).await?;
    }
    Ok(())
  }

  /// Completes `replay_module_effects` when the scan tells which modules are left in the graph:
  /// removes the files of the others, and does the actions that need the final graph.
  pub async fn update_reached_module_effects(
    &self,
    is_reached: impl Fn(ModuleIdx) -> bool,
  ) -> anyhow::Result<()> {
    let Some(module_effects) = &self.module_effects else {
      return Ok(());
    };
    let (left, returned) = module_effects.update_reached(is_reached);
    let removed = left
      .iter()
      .flat_map(|(_, actions)| actions)
      .filter_map(|action| self.reference_id_of(action))
      .filter(|reference_id| !module_effects.is_build_start_file(reference_id))
      .collect::<FxHashSet<_>>();
    for reference_id in &removed {
      self.file_emitter.remove_emitted(reference_id);
    }
    let returned = returned.into_iter().map(|(idx, _)| idx).collect::<FxHashSet<_>>();
    for (idx, mut actions) in module_effects.reached_modules(&FxHashSet::default()) {
      if returned.contains(&idx) {
        actions.retain(|action| !is_log(action));
      } else {
        actions.retain(|action| match self.reference_id_of(action) {
          // Another module can emit the same file as a module that left.
          Some(reference_id) => removed.contains(&reference_id),
          None => matches!(action, RecordedAction::RustModuleMeta { .. }),
        });
      }
      self.replay_cache_actions(idx, actions).await?;
    }
    self.replay_module_logs().await
  }

  /// Sends the logs of the modules that a partial scan did not scan. Does nothing the second time.
  pub async fn replay_module_logs(&self) -> anyhow::Result<()> {
    if let Some(module_effects) = &self.module_effects {
      for (idx, actions) in module_effects.take_unsent_logs() {
        self.replay_cache_actions(idx, actions).await?;
      }
    }
    Ok(())
  }

  /// The reference id of the file that the action emits.
  fn reference_id_of(&self, action: &RecordedAction) -> Option<ArcStr> {
    match action {
      RecordedAction::EmitFile { file, .. } => Some(self.file_emitter.reference_id_of_asset(file)),
      RecordedAction::EmitPrebuiltChunk(chunk) => {
        Some(self.file_emitter.assign_reference_id(&chunk.file_name))
      }
      _ => None,
    }
  }

  pub fn add_transform_dependency(&self, module_idx: ModuleIdx, dependency: WatchPath) {
    self.transform_dependencies.entry(module_idx).or_default().insert(dependency);
  }
}

impl Deref for PluginDriver {
  type Target = PluginHookOrders;
  fn deref(&self) -> &Self::Target {
    &self.hook_orders
  }
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum ContextLoadProgress {
  /// The module is loaded, transformed and parsed, and its module info has the code,
  /// but its imports are not resolved yet.
  Parsed,
  /// The imports are resolved and `moduleParsed` has run. A failed module task, or an id
  /// that no module task loads (e.g. an external module), is completed too.
  Completed,
}

struct ProgressWatchState {
  progress: Option<ContextLoadProgress>,
  closed: bool,
}

struct ProgressWatch {
  state: std::sync::Mutex<ProgressWatchState>,
  event: Event,
}

impl ProgressWatch {
  fn new(initial: Option<ContextLoadProgress>) -> Arc<Self> {
    Arc::new(Self {
      state: std::sync::Mutex::new(ProgressWatchState { progress: initial, closed: false }),
      event: Event::new(),
    })
  }
}

struct ProgressSender(Arc<ProgressWatch>);

impl ProgressSender {
  fn advance(&self, progress: ContextLoadProgress) {
    let changed = {
      let mut guard = self.0.state.lock().expect("progress watch lock poisoned");
      if guard.progress.is_some_and(|current| current >= progress) {
        false
      } else {
        guard.progress = Some(progress);
        true
      }
    };
    if changed {
      self.0.event.notify(usize::MAX);
    }
  }
}

impl Drop for ProgressSender {
  fn drop(&mut self) {
    {
      let mut guard = self.0.state.lock().expect("progress watch lock poisoned");
      guard.closed = true;
    }
    self.0.event.notify(usize::MAX);
  }
}

enum ContextLoadState {
  Reached(ContextLoadProgress),
  Waited(ProgressSender),
}

#[derive(Default)]
struct ContextLoadCompletionManager {
  states: DashMap<ModuleId, ContextLoadState>,
}

impl ContextLoadCompletionManager {
  pub async fn wait_for(&self, module_id: ModuleId, progress: ContextLoadProgress) {
    let watch = match self.states.entry(module_id) {
      dashmap::Entry::Vacant(guard) => {
        let watch = ProgressWatch::new(None);
        guard.insert(ContextLoadState::Waited(ProgressSender(Arc::clone(&watch))));
        watch
      }
      dashmap::Entry::Occupied(mut guard) => match guard.get() {
        ContextLoadState::Reached(reached) if *reached >= progress => return,
        ContextLoadState::Reached(reached) => {
          let watch = ProgressWatch::new(Some(*reached));
          guard.insert(ContextLoadState::Waited(ProgressSender(Arc::clone(&watch))));
          watch
        }
        ContextLoadState::Waited(sender) => Arc::clone(&sender.0),
      },
    };
    loop {
      let listener = {
        let guard = watch.state.lock().expect("progress watch lock poisoned");
        if guard.progress.is_some_and(|current| current >= progress) {
          return;
        }
        if guard.closed {
          // This happens when `.invalidate` is called before the module completes, which is not expected
          debug_assert!(false, "The sender was dropped while waiting for module load completion");
          tracing::warn!("The sender was dropped while waiting for module load completion");
          return;
        }
        watch.event.listen()
      };
      listener.await;
    }
  }

  pub fn advance(&self, module_id: ModuleId, progress: ContextLoadProgress) {
    match self.states.entry(module_id) {
      dashmap::Entry::Vacant(guard) => {
        guard.insert(ContextLoadState::Reached(progress));
      }
      dashmap::Entry::Occupied(mut guard) => match guard.get_mut() {
        ContextLoadState::Reached(reached) => *reached = (*reached).max(progress),
        ContextLoadState::Waited(sender) => sender.advance(progress),
      },
    }
  }

  pub fn invalidate(&self, module_id: &ModuleId) {
    self.states.remove(module_id);
  }

  pub fn clear(&self) {
    if !self.states.is_empty() {
      self.states.clear();
    }
  }
}
