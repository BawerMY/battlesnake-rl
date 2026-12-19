//! Decoupled UCT (DUCT) with PUCT selection for simultaneous moves.
//! Every alive snake keeps its own statistics at each node; the joint move indexes the child.

use crate::game::{rel_to_abs, Dir, Game, MAX_SNAKES};
use crate::rng::Rng;

#[derive(Clone, Copy, Debug)]
pub struct SearchCfg {
    pub c_puct: f32,
    pub fpu: f32,
    pub dirichlet_alpha: f32,
    pub dirichlet_eps: f32,
}

impl Default for SearchCfg {
    fn default() -> Self {
        SearchCfg { c_puct: 1.1, fpu: 0.2, dirichlet_alpha: 1.0, dirichlet_eps: 0.25 }
    }
}

#[derive(Clone)]
pub struct Node {
    pub state: Game,
    pub children: Vec<(u32, u32)>,
    pub evaluated: bool,
    pub terminal: bool,
    pub legal: [[bool; 3]; MAX_SNAKES],
    pub prior: [[f32; 3]; MAX_SNAKES],
    pub n: [[u32; 3]; MAX_SNAKES],
    pub w: [[f32; 3]; MAX_SNAKES],
    pub value: [f32; MAX_SNAKES],
}

impl Node {
    fn new(state: Game) -> Node {
        let terminal = state.is_over();
        let mut legal = [[true; 3]; MAX_SNAKES];
        let mut value = [0f32; MAX_SNAKES];
        for i in 0..state.n() {
            if state.snakes[i].alive() {
                legal[i] = state.legal_rel(i);
            } else {
                value[i] = state.score(i);
            }
        }
        if terminal {
            for i in 0..state.n() {
                value[i] = state.score(i);
            }
        }
        Node {
            state,
            children: Vec::new(),
            evaluated: terminal,
            terminal,
            legal,
            prior: [[1.0 / 3.0; 3]; MAX_SNAKES],
            n: [[0; 3]; MAX_SNAKES],
            w: [[0.0; 3]; MAX_SNAKES],
            value,
        }
    }
}

pub struct Tree {
    pub nodes: Vec<Node>,
    /// Snakes that are searched with statistics (others play a fixed move given in `fixed`).
    pub fixed: [Option<usize>; MAX_SNAKES],
}

/// A path to a leaf that needs network evaluation.
pub struct Leaf {
    pub path: Vec<(u32, [u8; MAX_SNAKES])>,
    pub node: u32,
}

impl Tree {
    pub fn new(root: Game) -> Tree {
        Tree { nodes: vec![Node::new(root)], fixed: [None; MAX_SNAKES] }
    }

    fn select(&self, ni: usize, cfg: &SearchCfg) -> [u8; MAX_SNAKES] {
        let node = &self.nodes[ni];
        let mut acts = [0u8; MAX_SNAKES];
        for i in 0..node.state.n() {
            if !node.state.snakes[i].alive() {
                continue;
            }
            if let Some(a) = self.fixed[i] {
                if ni == 0 {
                    acts[i] = a as u8;
                    continue;
                }
            }
            let tot: u32 = node.n[i].iter().sum();
            let sq = (tot as f32).sqrt().max(1.0);
            let mut best = -1e9f32;
            let mut ba = 0usize;
            for a in 0..3 {
                if !node.legal[i][a] {
                    continue;
                }
                let n = node.n[i][a];
                let q = if n > 0 { node.w[i][a] / n as f32 } else { node.value[i] - cfg.fpu };
                let u = cfg.c_puct * node.prior[i][a] * sq / (1.0 + n as f32);
                let s = q + u;
                if s > best {
                    best = s;
                    ba = a;
                }
            }
            acts[i] = ba as u8;
        }
        acts
    }

    fn child(&mut self, ni: usize, acts: [u8; MAX_SNAKES]) -> usize {
        let n = self.nodes[ni].state.n();
        let mut key = 0u32;
        for i in (0..n).rev() {
            key = key * 3 + acts[i] as u32;
        }
        if let Some(&(_, c)) = self.nodes[ni].children.iter().find(|(k, _)| *k == key) {
            return c as usize;
        }
        let st = &self.nodes[ni].state;
        let mut moves = [Dir::Up; MAX_SNAKES];
        for i in 0..n {
            if st.snakes[i].alive() {
                moves[i] = rel_to_abs(st.snakes[i].heading(), acts[i] as usize);
            }
        }
        let mut next = st.clone();
        next.step(&moves[..n], None);
        let idx = self.nodes.len();
        self.nodes.push(Node::new(next));
        self.nodes[ni].children.push((key, idx as u32));
        idx
    }

    /// Run selection until a leaf that needs evaluation; terminal leaves are backed up
    /// immediately (returns None in that case).
    pub fn descend(&mut self, cfg: &SearchCfg) -> Option<Leaf> {
        let mut path = Vec::new();
        let mut ni = 0usize;
        loop {
            if !self.nodes[ni].evaluated {
                return Some(Leaf { path, node: ni as u32 });
            }
            if self.nodes[ni].terminal {
                let v = self.nodes[ni].value;
                self.backup(&path, &v);
                return None;
            }
            let acts = self.select(ni, cfg);
            path.push((ni as u32, acts));
            ni = self.child(ni, acts);
            if path.len() > 200 {
                let v = self.nodes[ni].value;
                self.backup(&path, &v);
                return None;
            }
        }
    }

    /// Set the evaluation of a node: logits/value per alive snake (own view).
    pub fn set_eval(&mut self, ni: usize, snake: usize, logits: &[f32], v_self: f32) {
        let node = &mut self.nodes[ni];
        let legal = node.legal[snake];
        let m = logits.iter().cloned().fold(f32::MIN, f32::max);
        let mut p = [0f32; 3];
        let mut tot = 0.0;
        for a in 0..3 {
            if legal[a] {
                p[a] = (logits[a] - m).exp();
                tot += p[a];
            }
        }
        for a in 0..3 {
            p[a] /= tot.max(1e-12);
        }
        node.prior[snake] = p;
        node.value[snake] = v_self;
    }

    pub fn finish_eval(&mut self, leaf: &Leaf) {
        let ni = leaf.node as usize;
        self.nodes[ni].evaluated = true;
        let v = self.nodes[ni].value;
        self.backup(&leaf.path, &v);
    }

    fn backup(&mut self, path: &[(u32, [u8; MAX_SNAKES])], v: &[f32; MAX_SNAKES]) {
        for (ni, acts) in path {
            let node = &mut self.nodes[*ni as usize];
            for i in 0..node.state.n() {
                if !node.state.snakes[i].alive() {
                    continue;
                }
                let a = acts[i] as usize;
                node.n[i][a] += 1;
                node.w[i][a] += v[i];
            }
        }
    }

    pub fn add_root_noise(&mut self, cfg: &SearchCfg, rng: &mut Rng) {
        let root = &mut self.nodes[0];
        for i in 0..root.state.n() {
            if !root.state.snakes[i].alive() {
                continue;
            }
            let legal = root.legal[i];
            let mut g = [0f64; 3];
            let mut tot = 0.0;
            for a in 0..3 {
                if legal[a] {
                    g[a] = rng.gamma(cfg.dirichlet_alpha as f64);
                    tot += g[a];
                }
            }
            if tot <= 0.0 {
                continue;
            }
            for a in 0..3 {
                if legal[a] {
                    let e = cfg.dirichlet_eps;
                    root.prior[i][a] = (1.0 - e) * root.prior[i][a] + e * (g[a] / tot) as f32;
                }
            }
        }
    }

    /// Visit distribution at the root for snake i (falls back to the prior with no visits).
    pub fn root_policy(&self, i: usize) -> [f32; 3] {
        let root = &self.nodes[0];
        let tot: u32 = root.n[i].iter().sum();
        if tot == 0 {
            return root.prior[i];
        }
        let mut p = [0f32; 3];
        for a in 0..3 {
            p[a] = root.n[i][a] as f32 / tot as f32;
        }
        p
    }
}

/// Pick an action from a distribution with temperature (0 = argmax).
pub fn pick(p: &[f32; 3], temp: f32, rng: &mut Rng) -> usize {
    if temp <= 0.01 {
        let mut b = 0;
        for a in 1..3 {
            if p[a] > p[b] {
                b = a;
            }
        }
        return b;
    }
    let w: Vec<f32> = p.iter().map(|&x| if x > 0.0 { x.powf(1.0 / temp) } else { 0.0 }).collect();
    rng.weighted(&w)
}
