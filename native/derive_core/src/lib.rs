//! PyO3 entry point for ps2decomp's full native derivation pipeline (derive_core).

use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::Instant;

use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

mod analysis;
mod calls;
mod collect;
mod emit;
mod emu;
mod expr;
mod ffi_check;
mod model;
mod paths;
mod r5900;
mod structs;
mod testmem;
mod testplan;
mod typed;
mod vu0;

use collect::{CollectResult, VerifiedFunc, MAX_INSTRUCTIONS};
use emu::{DecodedImage, Machine};
use model::{FuncInfo, Layout};
use structs::{Catalog, TypeGraph};
use testmem::ProfilePool;

fn parse_func_list(list: &Bound<'_, PyAny>) -> PyResult<Vec<FuncInfo>> {
    let mut out = Vec::new();
    for item in list.try_iter()? {
        let d = item?.cast_into::<PyDict>()?;
        let addr: u32 = d.get_item("addr")?.ok_or_else(|| PyRuntimeError::new_err("missing addr"))?.extract()?;
        let end: u32 = d.get_item("end")?.ok_or_else(|| PyRuntimeError::new_err("missing end"))?.extract()?;
        let size: u32 = d.get_item("size")?.ok_or_else(|| PyRuntimeError::new_err("missing size"))?.extract()?;
        let has_return: bool = match d.get_item("has_return")? {
            Some(v) => v.is_truthy()?,
            None => false,
        };
        let callers_count: usize = match d.get_item("callers")? {
            Some(v) => v.len()?,
            None => 0,
        };
        let mut chunks = Vec::new();
        if let Some(ch) = d.get_item("chunks")? {
            if !ch.is_none() {
                for pair in ch.try_iter()? {
                    let pair_v: Vec<u32> = pair?.extract()?;
                    if pair_v.len() >= 2 {
                        chunks.push((pair_v[0], pair_v[1]));
                    }
                }
            }
        }
        out.push(FuncInfo { addr, end, size, has_return, callers_count, chunks });
    }
    Ok(out)
}

fn parse_layout(obj: &Bound<'_, PyAny>) -> PyResult<Layout> {
    Ok(Layout {
        gp: obj.getattr("gp")?.extract()?,
        image_start: obj.getattr("image_start")?.extract()?,
        image_end: obj.getattr("image_end")?.extract()?,
        scratch: obj.getattr("scratch")?.extract()?,
        scratch_size: obj.getattr("scratch_size")?.extract()?,
        stack_top: obj.getattr("stack_top")?.extract()?,
        stack_size: obj.getattr("stack_size")?.extract()?,
        return_sentinel: obj.getattr("return_sentinel")?.extract()?,
    })
}

/// Holds the state of a full native derivation run: verified derivations, recorded
/// expectations, recovered struct graph/catalog, and the check machine.
#[pyclass]
struct DeriveSession {
    layout: Layout,
    source_name: String,
    pool: Arc<ProfilePool>,
    check_machine: Machine,
    graph: TypeGraph,
    catalog: Option<Catalog>,
    verified: Vec<VerifiedFunc>,
    emitted_addrs: Vec<u32>,
    not_emitted: HashMap<u32, String>,
    rejected_unsupported: usize,
    rejected_untestable: usize,
    rejected_mismatch: usize,
    rejected_mismatched: Vec<u32>,
    rejected_untestable_reasons: HashMap<String, usize>,
    rejected_by_function: HashMap<u32, (String, String)>,
}

#[pymethods]
impl DeriveSession {
    /// Run full derivation and differential verification in Rust.
    #[staticmethod]
    #[pyo3(signature = (database, image, base, total_mem_size, layout_obj, callers_known, jobs, max_passes=6, verbose=true))]
    #[allow(clippy::too_many_arguments)]
    fn run(
        py: Python<'_>,
        database: &Bound<'_, PyDict>,
        image: &[u8],
        base: u32,
        total_mem_size: usize,
        layout_obj: &Bound<'_, PyAny>,
        callers_known: bool,
        jobs: usize,
        max_passes: usize,
        verbose: bool,
    ) -> PyResult<Self> {
        let layout = parse_layout(layout_obj)?;
        let funcs = parse_func_list(&database.get_item("functions")?.ok_or_else(|| PyRuntimeError::new_err("missing functions"))?)?;
        let external_funcs = match database.get_item("external_functions")? {
            Some(v) if !v.is_none() => parse_func_list(&v)?,
            _ => Vec::new(),
        };
        let mut xrefs_to = Vec::new();
        if let Some(xrefs) = database.get_item("xrefs")? {
            if !xrefs.is_none() {
                for x in xrefs.try_iter()? {
                    let xd = x?.cast_into::<PyDict>()?;
                    if let Some(to) = xd.get_item("to")? {
                        xrefs_to.push(to.extract::<u32>()?);
                    }
                }
            }
        }
        let source_name: String = database
            .get_item("meta")?
            .and_then(|m| m.cast_into::<PyDict>().ok())
            .and_then(|m| m.get_item("source").ok().flatten())
            .and_then(|s| s.extract().ok())
            .unwrap_or_default();

        let image_owned = image.to_vec();

        // Release the GIL for the entire CPU-intensive Rust pipeline!
        let (pool, check_machine, graph, collect_res) = py.detach(move || {
            let decoded = Arc::new(DecodedImage::new(base, &image_owned));
            let pool = Arc::new(ProfilePool::new(&layout));

            let candidates: Vec<FuncInfo> = funcs
                .iter()
                .filter(|f| f.size / 4 <= MAX_INSTRUCTIONS && f.has_return)
                .cloned()
                .collect();

            // Run struct recovery, call parameter analysis, and null-pointer discovery
            let graph = structs::recover(&funcs, &image_owned, base, &layout);
            let parameters = calls::analyze_parameters(&funcs, &external_funcs, &xrefs_to, &image_owned, base);
            let func_set: HashSet<u32> = parameters.args.keys().copied().collect();

            let mut discovery_machine = Machine::new(base, &image_owned, total_mem_size, layout, Arc::clone(&decoded));
            let seeds = testplan::prepare_test_memory(
                &mut discovery_machine,
                &funcs,
                &candidates,
                &graph,
                &pool,
                base,
                None,
                verbose,
            );

            // Clean worker machine template (seeds written, no discovery side effects)
            let mut worker_template = Machine::new(base, &image_owned, total_mem_size, layout, Arc::clone(&decoded));
            testplan::prepare_test_memory(
                &mut worker_template,
                &funcs,
                &[],
                &graph,
                &pool,
                base,
                Some(&seeds),
                false,
            );

            let collect_res: CollectResult = collect::collect(
                &candidates,
                &image_owned,
                base,
                &worker_template,
                &parameters,
                &func_set,
                &pool,
                callers_known,
                jobs,
                max_passes,
                verbose,
            );

            // Prepare check_machine with union of mapped pages
            let mut check_machine = worker_template;
            for &page in &collect_res.mapped_pages {
                check_machine.memory.map_page(page);
            }
            (pool, check_machine, graph, collect_res)
        });

        let emitted_addrs = collect_res.verified.iter().map(|v| v.func.addr).collect();
        Ok(DeriveSession {
            layout,
            source_name,
            pool,
            check_machine,
            graph,
            catalog: None,
            verified: collect_res.verified,
            emitted_addrs,
            not_emitted: HashMap::new(),
            rejected_unsupported: collect_res.rejected.unsupported,
            rejected_untestable: collect_res.rejected.untestable,
            rejected_mismatch: collect_res.rejected.mismatch,
            rejected_mismatched: collect_res.rejected.mismatched,
            rejected_untestable_reasons: collect_res.rejected.untestable_reasons,
            rejected_by_function: collect_res.rejected.by_function,
        })
    }

    fn stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        let strong = self.verified.iter().filter(|v| v.strong).count();
        let weak = self.verified.len() - strong;
        let total_callers: usize = self.verified.iter().map(|v| v.func.callers_count).sum();
        let total_bytes: u64 = self.verified.iter().map(|v| v.func.size as u64).sum();
        d.set_item("verified", self.verified.len())?;
        d.set_item("strong", strong)?;
        d.set_item("weak", weak)?;
        d.set_item("total_callers", total_callers)?;
        d.set_item("total_bytes", total_bytes)?;
        d.set_item("unsupported", self.rejected_unsupported)?;
        d.set_item("untestable", self.rejected_untestable)?;
        d.set_item("mismatch", self.rejected_mismatch)?;
        d.set_item("mismatched", &self.rejected_mismatched)?;
        let reasons = PyDict::new(py);
        for (k, v) in &self.rejected_untestable_reasons {
            reasons.set_item(k, *v)?;
        }
        d.set_item("untestable_reasons", reasons)?;
        Ok(d)
    }

    fn top_summaries(&self, limit: usize) -> Vec<(u32, usize, bool, usize, String)> {
        let mut sorted: Vec<&VerifiedFunc> = self.verified.iter().collect();
        sorted.sort_by(|a, b| b.func.callers_count.cmp(&a.func.callers_count));
        let mut out = Vec::new();
        for vf in sorted.into_iter().take(limit) {
            if let Some(summary) = emit::render_summary(&vf.derivation, self.layout) {
                out.push((
                    vf.func.addr,
                    vf.func.callers_count,
                    vf.derivation.is_straight_line(),
                    vf.derivation.paths.len(),
                    summary,
                ));
            }
        }
        out
    }

    /// Add derived evidence to the struct graph and build the Catalog.
    /// Returns (num_types, evidence_fields_added, elapsed_secs).
    fn build_catalog(&mut self, py: Python<'_>) -> (usize, usize, f64) {
        let layout = self.layout;
        py.detach(|| {
            let started = Instant::now();
            let evidence = typed::add_derived_evidence(&mut self.graph, &self.verified, layout, 4);
            let cat = Catalog::build(self.graph.clone());
            let count = cat.roots.len();
            self.catalog = Some(cat);
            (count, evidence, started.elapsed().as_secs_f64())
        })
    }

    /// Emit accessors.cpp (and types.h if catalog was built).
    /// Returns number of emitted functions.
    #[pyo3(signature = (out_dir, untyped=false, verbose=true))]
    fn emit(&mut self, py: Python<'_>, out_dir: &str, untyped: bool, verbose: bool) -> PyResult<usize> {
        let out_dir_s = out_dir.to_string();
        let source_name = self.source_name.clone();
        let layout = self.layout;
        let res = py.detach(|| {
            let cat = if untyped { None } else { self.catalog.as_ref() };
            emit::emit(&self.verified, &out_dir_s, &source_name, cat, layout, verbose)
        });
        match res {
            Ok(er) => {
                self.emitted_addrs = er.emitted_addrs;
                for (a, why) in er.not_emitted {
                    self.not_emitted.insert(a, why);
                }
                for &a in &self.emitted_addrs {
                    self.not_emitted.remove(&a);
                }
                let emitted_set: HashSet<u32> = self.emitted_addrs.iter().copied().collect();
                self.verified.retain(|v| emitted_set.contains(&v.func.addr));
                Ok(self.verified.len())
            }
            Err(e) => Err(PyRuntimeError::new_err(e)),
        }
    }

    /// Drop functions (e.g. ones that failed to compile or disagreed) and record why.
    fn drop_functions(&mut self, addresses: Vec<u32>, reason: &str) {
        let drop_set: HashSet<u32> = addresses.iter().copied().collect();
        for a in addresses {
            self.not_emitted.insert(a, reason.to_string());
        }
        self.verified.retain(|v| !drop_set.contains(&v.func.addr));
        self.emitted_addrs.retain(|a| !drop_set.contains(a));
    }

    /// Run the compiled shared library directly in Rust against recorded expectations.
    /// Returns (kept_addrs, disagreed_addrs, untestable_addrs).
    fn run_compiled_check(&mut self, py: Python<'_>, dll_path: &str) -> PyResult<(Vec<u32>, Vec<u32>, Vec<u32>)> {
        let dll_s = dll_path.to_string();
        let res = py.detach(|| {
            ffi_check::run_compiled_check(
                &dll_s,
                &self.verified,
                &self.emitted_addrs,
                &mut self.check_machine,
                &self.pool,
            )
        });
        match res {
            Ok(cr) => Ok((cr.kept, cr.disagreed, cr.untestable)),
            Err(e) => Err(PyRuntimeError::new_err(e)),
        }
    }

    /// Return verified entries for CSV generation: list of (addr, tested, strong).
    fn verified_rows(&self) -> Vec<(u32, usize, bool)> {
        self.verified.iter().map(|v| (v.func.addr, v.tested, v.strong)).collect()
    }

    /// Return merged refusals dict: {"0xXXXXXXXX": [category, reason]}.
    fn refusals<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let mut merged: HashMap<u32, (&str, &str)> = HashMap::new();
        for (a, (cat, why)) in &self.rejected_by_function {
            merged.insert(*a, (cat.as_str(), why.as_str()));
        }
        for (a, why) in &self.not_emitted {
            merged.insert(*a, ("dropped", why.as_str()));
        }
        let mut keys: Vec<u32> = merged.keys().copied().collect();
        keys.sort_unstable();
        let d = PyDict::new(py);
        for a in keys {
            let (cat, why) = merged[&a];
            let pair = PyList::new(py, [cat, why])?;
            d.set_item(format!("0x{:08X}", a), pair)?;
        }
        Ok(d)
    }
}

/// Expose PyRandom helpers so tests can verify bit-for-bit equality with Python random.Random.
#[pyfunction]
fn test_pyrandom_u64(seed: u64, count: usize) -> Vec<u32> {
    let mut rng = testmem::PyRandom::from_u64(seed);
    (0..count).map(|_| rng.next_u32()).collect()
}

#[pyfunction]
fn test_pyrandom_str(seed: &str, count: usize) -> Vec<u32> {
    let mut rng = testmem::PyRandom::from_str(seed);
    (0..count).map(|_| rng.next_u32()).collect()
}

#[pyfunction]
fn test_build_profile(kind: &str, seed: u64, layout_obj: &Bound<'_, PyAny>) -> PyResult<Vec<u8>> {
    let layout = parse_layout(layout_obj)?;
    let prof = testmem::PROFILES
        .iter()
        .copied()
        .find(|p| p.name() == kind)
        .ok_or_else(|| PyRuntimeError::new_err(format!("unknown profile {}", kind)))?;
    Ok(testmem::build_profile(prof, seed % 16, &layout))
}

#[pyfunction]
fn test_page_contents(page: u32, layout_obj: &Bound<'_, PyAny>) -> PyResult<Vec<u8>> {
    let layout = parse_layout(layout_obj)?;
    Ok(testmem::page_contents(page, &layout))
}

#[pymodule]
fn derive_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<DeriveSession>()?;
    m.add_function(wrap_pyfunction!(test_pyrandom_u64, m)?)?;
    m.add_function(wrap_pyfunction!(test_pyrandom_str, m)?)?;
    m.add_function(wrap_pyfunction!(test_build_profile, m)?)?;
    m.add_function(wrap_pyfunction!(test_page_contents, m)?)?;
    Ok(())
}
