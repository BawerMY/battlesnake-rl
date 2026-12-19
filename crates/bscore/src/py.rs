//! Python bindings.

use crate::encode::{action_to_dir, GLOBALS, PLANES, SIDE};
use crate::game::{Game, Pt, Snake, MAX_HEALTH};
use crate::pool::{Pool, PoolCfg};
use crate::replay::Replay;
use crate::rng::Rng;
use crate::search::{SearchCfg, Tree};
use numpy::{PyArray1, PyArrayMethods, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

type Arrays<'py> = (Bound<'py, PyAny>, Bound<'py, PyAny>);

fn arrays<'py>(py: Python<'py>, planes: Vec<u8>, glob: Vec<f32>) -> PyResult<Arrays<'py>> {
    let m = glob.len() / GLOBALS;
    let p = PyArray1::from_vec(py, planes).reshape([m, PLANES, SIDE, SIDE])?;
    let g = PyArray1::from_vec(py, glob).reshape([m, GLOBALS])?;
    Ok((p.into_any(), g.into_any()))
}

fn apply_kwargs(cfg: &mut PoolCfg, kw: Option<&Bound<'_, PyDict>>) -> PyResult<()> {
    let Some(kw) = kw else { return Ok(()) };
    for (k, v) in kw.iter() {
        let k: String = k.extract()?;
        match k.as_str() {
            "sims_full" => cfg.sims_full = v.extract()?,
            "sims_fast" => cfg.sims_fast = v.extract()?,
            "p_full" => cfg.p_full = v.extract()?,
            "temp_turns" => cfg.temp_turns = v.extract()?,
            "temp_early" => cfg.temp_early = v.extract()?,
            "temp_late" => cfg.temp_late = v.extract()?,
            "max_turns" => cfg.max_turns = v.extract()?,
            "p_old" => cfg.p_old = v.extract()?,
            "lineup" => cfg.lineup = v.extract()?,
            "policy_only" => cfg.policy_only = v.extract()?,
            "noise" => cfg.noise = v.extract()?,
            "record" => cfg.record = v.extract()?,
            "scripted_temp" => cfg.scripted_temp = v.extract()?,
            "c_puct" => cfg.search.c_puct = v.extract()?,
            "fpu" => cfg.search.fpu = v.extract()?,
            "dirichlet_alpha" => cfg.search.dirichlet_alpha = v.extract()?,
            "dirichlet_eps" => cfg.search.dirichlet_eps = v.extract()?,
            other => return Err(PyValueError::new_err(format!("unknown option {other}"))),
        }
    }
    Ok(())
}

#[pyclass(name = "Pool")]
pub struct PyPool {
    inner: Pool,
}

#[pymethods]
impl PyPool {
    #[new]
    #[pyo3(signature = (n_slots, seed, has_old=false, **kw))]
    fn new(n_slots: usize, seed: u64, has_old: bool, kw: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        let mut cfg = PoolCfg::default();
        apply_kwargs(&mut cfg, kw)?;
        Ok(PyPool { inner: Pool::new(n_slots, seed, cfg, has_old) })
    }

    #[pyo3(signature = (**kw))]
    fn configure(&mut self, kw: Option<&Bound<'_, PyDict>>) -> PyResult<()> {
        apply_kwargs(&mut self.inner.cfg, kw)
    }

    fn set_has_old(&mut self, v: bool) {
        self.inner.has_old = v;
    }

    /// Returns (planes [M,11,21,21], globals [M,5], nets [M]) of positions to evaluate.
    fn prepare<'py>(&mut self, py: Python<'py>) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>, Bound<'py, PyAny>)> {
        let inner = &mut self.inner;
        let prep = py.detach(|| inner.prepare());
        let nets = PyArray1::from_vec(py, prep.nets).into_any();
        let (p, g) = arrays(py, prep.planes, prep.glob)?;
        Ok((p, g, nets))
    }

    fn apply(&mut self, py: Python<'_>, logits: PyReadonlyArray2<'_, f32>, values: PyReadonlyArray2<'_, f32>) -> PyResult<()> {
        if logits.shape()[1] != 3 || values.shape()[1] != 4 {
            return Err(PyValueError::new_err("logits must be [M,3] and values [M,4]"));
        }
        let l = logits.as_slice()?.to_vec();
        let v = values.as_slice()?.to_vec();
        let inner = &mut self.inner;
        py.detach(|| inner.apply(&l, &v));
        Ok(())
    }

    /// Move finished samples into the replay buffer; returns how many.
    fn drain_into(&mut self, replay: &mut PyReplay) -> usize {
        let v = self.inner.drain_samples();
        let n = v.len();
        for s in v {
            replay.inner.add(s);
        }
        n
    }

    fn drain_samples(&mut self) -> usize {
        self.inner.drain_samples().len()
    }

    /// List of (seats, scores, turns) for games finished since the last call.
    fn results(&mut self) -> Vec<(Vec<u8>, Vec<f32>, u32)> {
        self.inner.drain_results().into_iter().map(|r| (r.seats, r.scores, r.turns)).collect()
    }
}

#[pyclass(name = "Replay")]
pub struct PyReplay {
    inner: Replay,
    rng: Rng,
}

#[pymethods]
impl PyReplay {
    #[new]
    #[pyo3(signature = (cap, seed=0))]
    fn new(cap: usize, seed: u64) -> Self {
        PyReplay { inner: Replay::new(cap), rng: Rng::new(seed ^ 0xABCDEF) }
    }
    fn __len__(&self) -> usize {
        self.inner.len()
    }
    #[getter]
    fn total_added(&self) -> u64 {
        self.inner.total_added
    }
    #[getter]
    fn cap(&self) -> usize {
        self.inner.cap
    }
    fn set_cap(&mut self, cap: usize) {
        self.inner.set_cap(cap)
    }
    /// Add samples from all-scripted games (imitation head start).
    #[pyo3(signature = (n_games, seed, temp=10.0, every=1))]
    fn add_scripted(&mut self, py: Python<'_>, n_games: usize, seed: u64, temp: f32, every: usize) -> usize {
        let v = py.detach(|| crate::pool::scripted_games(n_games, seed, temp, every));
        let n = v.len();
        for s in v {
            self.inner.add(s);
        }
        n
    }
    /// Returns (planes, globals, policy [B,3], value [B,4], mask [B,3]).
    #[pyo3(signature = (batch, mirror=true))]
    fn sample<'py>(&mut self, py: Python<'py>, batch: usize, mirror: bool) -> PyResult<Bound<'py, pyo3::types::PyTuple>> {
        if self.inner.len() == 0 {
            return Err(PyValueError::new_err("empty replay"));
        }
        let inner = &self.inner;
        let rng = &mut self.rng;
        let b = py.detach(|| inner.sample(batch, rng, mirror));
        let (p, g) = arrays(py, b.planes, b.glob)?;
        let pol = PyArray1::from_vec(py, b.policy).reshape([batch, 3])?.into_any();
        let val = PyArray1::from_vec(py, b.value).reshape([batch, 4])?.into_any();
        let mask = PyArray1::from_vec(py, b.mask).reshape([batch, 3])?.into_any();
        pyo3::types::PyTuple::new(py, [p, g, pol, val, mask])
    }
    fn save(&self, path: &str) -> PyResult<()> {
        self.inner.save(path).map_err(|e| PyValueError::new_err(e.to_string()))
    }
    #[staticmethod]
    #[pyo3(signature = (path, seed=0))]
    fn load(path: &str, seed: u64) -> PyResult<PyReplay> {
        let inner = Replay::load(path).map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(PyReplay { inner, rng: Rng::new(seed ^ 0x1234) })
    }
}

/// Parse a Battlesnake /move request into a Game and our snake index.
pub fn game_from_request(js: &str) -> Result<(Game, usize), String> {
    let v: serde_json::Value = serde_json::from_str(js).map_err(|e| e.to_string())?;
    let board = &v["board"];
    let pt = |p: &serde_json::Value| Pt::new(p["x"].as_i64().unwrap_or(0) as i32, p["y"].as_i64().unwrap_or(0) as i32);
    let you = v["you"]["id"].as_str().ok_or("missing you.id")?.to_string();
    let mut snakes = vec![];
    let mut me = None;
    for (i, s) in board["snakes"].as_array().ok_or("missing board.snakes")?.iter().enumerate() {
        let body: Vec<Pt> = s["body"].as_array().ok_or("missing body")?.iter().map(pt).collect();
        if body.is_empty() {
            continue;
        }
        if s["id"].as_str() == Some(you.as_str()) {
            me = Some(i);
        }
        snakes.push(Snake { body, health: s["health"].as_i64().unwrap_or(MAX_HEALTH as i64) as i32, elim_turn: None });
    }
    let food = board["food"].as_array().map(|a| a.iter().map(pt).collect()).unwrap_or_default();
    let turn = v["turn"].as_u64().unwrap_or(0) as u32;
    let me = me.ok_or("you not on board")?;
    if snakes.len() > 4 {
        return Err("more than 4 snakes".into());
    }
    Ok((Game { snakes, food, turn }, me))
}

/// Single-position search for the live server.
#[pyclass(name = "Analyzer")]
pub struct PyAnalyzer {
    tree: Tree,
    me: usize,
    cfg: SearchCfg,
    leaf: Option<crate::search::Leaf>,
    snakes: Vec<usize>,
    sims: u32,
}

#[pymethods]
impl PyAnalyzer {
    #[new]
    fn new(request_json: &str) -> PyResult<Self> {
        let (g, me) = game_from_request(request_json).map_err(PyValueError::new_err)?;
        Ok(PyAnalyzer { tree: Tree::new(g), me, cfg: SearchCfg::default(), leaf: None, snakes: vec![], sims: 0 })
    }
    #[getter]
    fn sims(&self) -> u32 {
        self.sims
    }
    /// Next positions to evaluate, or None when the tree is exhausted (terminal everywhere).
    fn prepare<'py>(&mut self, py: Python<'py>) -> PyResult<Option<Arrays<'py>>> {
        for _ in 0..64 {
            match self.tree.descend(&self.cfg) {
                None => {
                    self.sims += 1;
                    continue;
                }
                Some(leaf) => {
                    let st = &self.tree.nodes[leaf.node as usize].state;
                    let mut planes = vec![];
                    let mut glob = vec![];
                    self.snakes.clear();
                    for i in 0..st.n() {
                        if !st.snakes[i].alive() {
                            continue;
                        }
                        let o = planes.len();
                        planes.resize(o + crate::encode::PLANE_LEN, 0u8);
                        let og = glob.len();
                        glob.resize(og + GLOBALS, 0.0);
                        crate::encode::encode(st, i, false, &mut planes[o..], &mut glob[og..]);
                        self.snakes.push(i);
                    }
                    self.leaf = Some(leaf);
                    return Ok(Some(arrays(py, planes, glob)?));
                }
            }
        }
        Ok(None)
    }
    fn apply(&mut self, logits: PyReadonlyArray2<'_, f32>, values: PyReadonlyArray2<'_, f32>) -> PyResult<()> {
        let l = logits.as_slice()?;
        let v = values.as_slice()?;
        let Some(leaf) = self.leaf.take() else { return Ok(()) };
        for (k, &i) in self.snakes.iter().enumerate() {
            self.tree.set_eval(leaf.node as usize, i, &l[k * 3..k * 3 + 3], v[k * 4]);
        }
        self.tree.finish_eval(&leaf);
        self.sims += 1;
        Ok(())
    }
    /// Index of our snake in board.snakes order.
    #[getter]
    fn me(&self) -> usize {
        self.me
    }
    /// Network input for snake `i` at the root: (planes u8 [1,11,21,21] = value*64, globals f32 [1,5]).
    fn encode_root<'py>(&self, py: Python<'py>, i: usize) -> PyResult<Arrays<'py>> {
        let st = &self.tree.nodes[0].state;
        if i >= st.n() {
            return Err(PyValueError::new_err("no such snake"));
        }
        let mut planes = vec![0u8; crate::encode::PLANE_LEN];
        let mut glob = vec![0f32; GLOBALS];
        crate::encode::encode(st, i, false, &mut planes, &mut glob);
        arrays(py, planes, glob)
    }
    /// Search statistics at the root, one dict per snake (board.snakes order). Actions are
    /// relative (forward, left, right); `dirs` gives the matching absolute moves.
    fn root_stats<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        let root = &self.tree.nodes[0];
        let st = &root.state;
        let mut out = vec![];
        for i in 0..st.n() {
            let d = PyDict::new(py);
            let s = &st.snakes[i];
            d.set_item("alive", s.alive())?;
            d.set_item("length", s.len())?;
            d.set_item("health", s.health)?;
            if s.alive() {
                let q: Vec<f32> = (0..3).map(|a| if root.n[i][a] > 0 { root.w[i][a] / root.n[i][a] as f32 } else { f32::NAN }).collect();
                let dirs: Vec<&str> = (0..3).map(|a| action_to_dir(st, i, a, false).name()).collect();
                d.set_item("legal", root.legal[i].to_vec())?;
                d.set_item("prior", root.prior[i].to_vec())?;
                d.set_item("visits", root.n[i].to_vec())?;
                d.set_item("q", q)?;
                d.set_item("dirs", dirs)?;
                d.set_item("value", root.value[i])?;
            }
            out.push(d);
        }
        Ok(out)
    }
    /// Root visit distribution (forward, left, right) for us.
    fn policy(&self) -> [f32; 3] {
        self.tree.root_policy(self.me)
    }
    /// Chosen move as "up"/"down"/"left"/"right". With `mixed`, sample between moves
    /// whose visits are within 10% of the best.
    #[pyo3(signature = (mixed=true, seed=0))]
    fn best_move(&self, mixed: bool, seed: u64) -> String {
        let root = &self.tree.nodes[0];
        let p = self.tree.root_policy(self.me);
        let legal = root.legal[self.me];
        let mut best = 0;
        for a in 0..3 {
            if (legal[a] && !legal[best]) || (legal[a] == legal[best] && p[a] > p[best]) {
                best = a;
            }
        }
        let mut a = best;
        if mixed {
            let close: Vec<usize> = (0..3).filter(|&x| legal[x] && p[x] >= 0.9 * p[best] && p[x] > 0.0).collect();
            if close.len() > 1 {
                let mut rng = Rng::new(seed);
                let w: Vec<f32> = close.iter().map(|&x| p[x]).collect();
                a = close[rng.weighted(&w)];
            }
        }
        action_to_dir(&root.state, self.me, a, false).name().to_string()
    }
}

/// Apply one turn (no food spawning) to a /move-style request; moves in board.snakes order.
/// Returns JSON {"snakes":[{"alive","body","health"}],"food":[[x,y]]}.
#[pyfunction]
fn simulate(request_json: &str, moves: Vec<String>) -> PyResult<String> {
    let (mut g, _) = game_from_request(request_json).map_err(PyValueError::new_err)?;
    let mv: Vec<crate::game::Dir> = moves.iter().map(|m| crate::game::Dir::parse(m).unwrap_or(crate::game::Dir::Up)).collect();
    g.step(&mv, None);
    let snakes: Vec<serde_json::Value> = g
        .snakes
        .iter()
        .map(|s| serde_json::json!({"alive": s.alive(), "health": s.health, "body": s.body.iter().map(|p| [p.x, p.y]).collect::<Vec<_>>()}))
        .collect();
    let food: Vec<[i8; 2]> = g.food.iter().map(|p| [p.x, p.y]).collect();
    Ok(serde_json::json!({"snakes": snakes, "food": food}).to_string())
}

#[pymodule]
fn bscore(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyPool>()?;
    m.add_class::<PyReplay>()?;
    m.add_class::<PyAnalyzer>()?;
    m.add_function(wrap_pyfunction!(simulate, m)?)?;
    m.add("PLANES", PLANES)?;
    m.add("SIDE", SIDE)?;
    m.add("GLOBALS", GLOBALS)?;
    Ok(())
}
