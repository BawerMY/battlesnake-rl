//! Many concurrent games driven in lock-step: `prepare` collects the positions that need a
//! network evaluation, `apply` feeds the results back. Used for self-play and for matches.

use crate::encode::{encode, value_order, GLOBALS, PLANE_LEN};
use crate::game::{rel_to_abs, Dir, Game, MAX_SNAKES};
use crate::replay::Sample;
use crate::rng::Rng;
use crate::scripted;
use crate::search::{pick, Leaf, SearchCfg, Tree};
use rayon::prelude::*;

/// Seat codes: 0 = current net with search, 1 = opponent net (policy only), 100.. = scripted style.
pub const SEAT_NET: u8 = 0;
pub const SEAT_OLD: u8 = 1;
pub const SEAT_SCRIPT: u8 = 100;

#[derive(Clone, Debug)]
pub struct PoolCfg {
    pub sims_full: u32,
    pub sims_fast: u32,
    pub p_full: f32,
    pub temp_turns: u32,
    pub temp_early: f32,
    pub temp_late: f32,
    pub max_turns: u32,
    /// Self-play: probability that a game includes 1-2 opponent-net seats.
    pub p_old: f32,
    /// Fixed seat line-up for matches (shuffled per game); None = self-play.
    pub lineup: Option<Vec<u8>>,
    /// Current net plays from its raw policy (no search).
    pub policy_only: bool,
    pub noise: bool,
    pub record: bool,
    pub scripted_temp: f32,
    pub search: SearchCfg,
}

impl Default for PoolCfg {
    fn default() -> Self {
        PoolCfg {
            sims_full: 64,
            sims_fast: 16,
            p_full: 0.25,
            temp_turns: 10,
            temp_early: 1.0,
            temp_late: 0.3,
            max_turns: 1000,
            p_old: 0.0,
            lineup: None,
            policy_only: false,
            noise: true,
            record: true,
            scripted_temp: 10.0,
            search: SearchCfg::default(),
        }
    }
}

#[derive(Clone, Copy)]
struct Req {
    snake: u8,
    net: u8,
    /// Tree node holding the position; None = the real game (opponent-net root view).
    node: Option<u32>,
}

#[derive(Clone, Debug)]
pub struct GameResult {
    pub seats: Vec<u8>,
    pub scores: Vec<f32>,
    pub turns: u32,
}

struct Rec {
    state: Game,
    me: u8,
    policy: [f32; 3],
}

struct Slot {
    rng: Rng,
    game: Game,
    seats: Vec<u8>,
    tree: Option<Tree>,
    old_moves: [Option<usize>; MAX_SNAKES],
    old_done: bool,
    sims_done: u32,
    sims_target: u32,
    full: bool,
    recs: Vec<Rec>,
    reqs: Vec<Req>,
    leaf: Option<Leaf>,
    leaf_is_old: bool,
    out_samples: Vec<Sample>,
    out_results: Vec<GameResult>,
}

impl Slot {
    fn new(seed: u64, cfg: &PoolCfg, has_old: bool) -> Slot {
        let mut s = Slot {
            rng: Rng::new(seed),
            game: Game { snakes: vec![], food: vec![], turn: 0 },
            seats: vec![],
            tree: None,
            old_moves: [None; MAX_SNAKES],
            old_done: false,
            sims_done: 0,
            sims_target: 0,
            full: false,
            recs: vec![],
            reqs: vec![],
            leaf: None,
            leaf_is_old: false,
            out_samples: vec![],
            out_results: vec![],
        };
        s.new_game(cfg, has_old);
        s
    }

    fn new_game(&mut self, cfg: &PoolCfg, has_old: bool) {
        self.game = Game::new_standard(4, &mut self.rng);
        self.seats = match &cfg.lineup {
            Some(l) => {
                let mut l = l.clone();
                self.rng.shuffle(&mut l);
                l
            }
            None => {
                let mut s = vec![SEAT_NET; 4];
                if has_old && self.rng.f32() < cfg.p_old {
                    let k = 1 + self.rng.below(2) as usize;
                    let mut idx = vec![0, 1, 2, 3];
                    self.rng.shuffle(&mut idx);
                    for &i in idx.iter().take(k) {
                        s[i] = SEAT_OLD;
                    }
                }
                s
            }
        };
        self.recs.clear();
        self.start_turn(cfg);
    }

    fn start_turn(&mut self, cfg: &PoolCfg) {
        self.tree = None;
        self.old_moves = [None; MAX_SNAKES];
        self.old_done = false;
        self.sims_done = 0;
        self.full = self.rng.f32() < cfg.p_full;
        self.sims_target = if cfg.policy_only { 1 } else if self.full { cfg.sims_full } else { cfg.sims_fast }.max(1);
    }

    fn net_alive(&self) -> bool {
        (0..self.game.n()).any(|i| self.seats[i] == SEAT_NET && self.game.snakes[i].alive())
    }

    fn finish_game(&mut self, cfg: &PoolCfg, has_old: bool) {
        let n = self.game.n();
        let scores: Vec<f32> = (0..n).map(|i| self.game.score(i)).collect();
        for r in self.recs.drain(..) {
            let order = value_order(&r.state, r.me as usize);
            let mut value = [0f32; 4];
            for k in 0..4 {
                if order[k] != usize::MAX {
                    value[k] = scores[order[k]];
                }
            }
            self.out_samples.push(Sample { game: r.state, me: r.me, policy: r.policy, value });
        }
        self.out_results.push(GameResult { seats: self.seats.clone(), scores, turns: self.game.turn });
        self.new_game(cfg, has_old);
    }

    fn make_move(&mut self, cfg: &PoolCfg) {
        let n = self.game.n();
        let temp = if self.game.turn < cfg.temp_turns { cfg.temp_early } else { cfg.temp_late };
        let mut moves = [Dir::Up; MAX_SNAKES];
        let tree = self.tree.take();
        for i in 0..n {
            let s = &self.game.snakes[i];
            if !s.alive() {
                continue;
            }
            let a = match self.seats[i] {
                SEAT_NET => {
                    let t = tree.as_ref().unwrap();
                    let pol = if cfg.policy_only { t.nodes[0].prior[i] } else { t.root_policy(i) };
                    if cfg.record && self.full && !cfg.policy_only {
                        self.recs.push(Rec { state: self.game.clone(), me: i as u8, policy: pol });
                    }
                    pick(&pol, if cfg.policy_only { 0.0 } else { temp }, &mut self.rng)
                }
                _ => self.old_moves[i].unwrap_or(0),
            };
            moves[i] = rel_to_abs(s.heading(), a);
        }
        self.game.step(&moves[..n], Some(&mut self.rng));
        self.start_turn(cfg);
    }

    /// Advance until this slot needs evaluations; fills self.reqs/planes/glob.
    fn prepare(&mut self, cfg: &PoolCfg, has_old: bool) {
        self.reqs.clear();
        let mut guard = 0;
        loop {
            guard += 1;
            if guard > 100_000 {
                panic!("slot stuck");
            }
            if self.game.is_over() || self.game.turn >= cfg.max_turns || !self.net_alive() {
                self.finish_game(cfg, has_old);
                continue;
            }
            let n = self.game.n();
            // opponent-net seats: one raw-policy evaluation of the root
            if !self.old_done {
                self.old_done = true;
                let olds: Vec<usize> =
                    (0..n).filter(|&i| self.seats[i] == SEAT_OLD && self.game.snakes[i].alive()).collect();
                if !olds.is_empty() {
                    for i in olds {
                        self.reqs.push(Req { snake: i as u8, net: SEAT_OLD, node: None });
                    }
                    self.leaf_is_old = true;
                    return;
                }
            }
            if self.tree.is_none() {
                let mut t = Tree::new(self.game.clone());
                for i in 0..n {
                    if self.seats[i] != SEAT_NET && self.game.snakes[i].alive() {
                        let a = match self.seats[i] {
                            SEAT_OLD => self.old_moves[i].unwrap_or(0),
                            code => scripted::choose(
                                &self.game,
                                i,
                                scripted::style_from(code.saturating_sub(SEAT_SCRIPT)),
                                cfg.scripted_temp,
                                &mut self.rng,
                            ),
                        };
                        self.old_moves[i] = Some(a);
                        t.fixed[i] = Some(a);
                    }
                }
                self.tree = Some(t);
            }
            if self.sims_done >= self.sims_target {
                self.make_move(cfg);
                continue;
            }
            let leaf = self.tree.as_mut().unwrap().descend(&cfg.search);
            match leaf {
                None => {
                    self.sims_done += 1;
                }
                Some(leaf) => {
                    let ni = leaf.node as usize;
                    let st = &self.tree.as_ref().unwrap().nodes[ni].state;
                    for i in 0..st.n() {
                        if st.snakes[i].alive() {
                            self.reqs.push(Req { snake: i as u8, net: SEAT_NET, node: Some(ni as u32) });
                        }
                    }
                    self.leaf = Some(leaf);
                    self.leaf_is_old = false;
                    return;
                }
            }
        }
    }

    fn encode_views(&self, planes: &mut [u8], glob: &mut [f32]) {
        for (k, r) in self.reqs.iter().enumerate() {
            let st = match r.node {
                None => &self.game,
                Some(ni) => &self.tree.as_ref().unwrap().nodes[ni as usize].state,
            };
            encode(
                st,
                r.snake as usize,
                false,
                &mut planes[k * PLANE_LEN..(k + 1) * PLANE_LEN],
                &mut glob[k * GLOBALS..(k + 1) * GLOBALS],
            );
        }
    }

    fn apply(&mut self, cfg: &PoolCfg, rng_noise: bool, logits: &[f32], values: &[f32]) {
        if self.reqs.is_empty() {
            return;
        }
        if self.leaf_is_old {
            let temp = if self.game.turn < cfg.temp_turns { cfg.temp_early } else { cfg.temp_late };
            for (k, r) in self.reqs.iter().enumerate() {
                let i = r.snake as usize;
                let legal = self.game.legal_rel(i);
                let lg = &logits[k * 3..k * 3 + 3];
                let m = lg.iter().cloned().fold(f32::MIN, f32::max);
                let mut p = [0f32; 3];
                for a in 0..3 {
                    if legal[a] {
                        p[a] = (lg[a] - m).exp();
                    }
                }
                let t = if cfg.lineup.is_some() { 0.0 } else { temp };
                self.old_moves[i] = Some(pick(&p, t, &mut self.rng));
            }
            self.reqs.clear();
            return;
        }
        let leaf = self.leaf.take().unwrap();
        let ni = leaf.node as usize;
        let tree = self.tree.as_mut().unwrap();
        for (k, r) in self.reqs.iter().enumerate() {
            tree.set_eval(ni, r.snake as usize, &logits[k * 3..k * 3 + 3], values[k * 4]);
        }
        let was_root = ni == 0;
        tree.finish_eval(&leaf);
        if was_root && rng_noise && self.full && !cfg.policy_only {
            tree.add_root_noise(&cfg.search, &mut self.rng);
        }
        self.sims_done += 1;
        self.reqs.clear();
    }
}

pub struct Pool {
    slots: Vec<Slot>,
    pub cfg: PoolCfg,
    pub has_old: bool,
    offsets: Vec<usize>,
    pub games_done: u64,
    pub samples_done: u64,
}

pub struct Prepared {
    pub planes: Vec<u8>,
    pub glob: Vec<f32>,
    pub nets: Vec<u8>,
}

impl Pool {
    pub fn new(n_slots: usize, seed: u64, cfg: PoolCfg, has_old: bool) -> Pool {
        let slots = (0..n_slots)
            .into_par_iter()
            .map(|i| Slot::new(seed.wrapping_mul(1_000_003).wrapping_add(i as u64 * 7919 + 1), &cfg, has_old))
            .collect();
        Pool { slots, cfg, has_old, offsets: vec![], games_done: 0, samples_done: 0 }
    }

    pub fn prepare(&mut self) -> Prepared {
        let cfg = &self.cfg;
        let has_old = self.has_old;
        self.slots.par_iter_mut().for_each(|s| s.prepare(cfg, has_old));
        // Order: slots with current-net requests first, then opponent-net ones, so that
        // planes[..n_new] are all current-net views.
        let n = self.slots.len();
        let is_old: Vec<bool> = self.slots.iter().map(|s| s.reqs.first().map_or(false, |r| r.net != SEAT_NET)).collect();
        let order: Vec<usize> = (0..n).filter(|&i| !is_old[i]).chain((0..n).filter(|&i| is_old[i])).collect();
        let counts_sorted: Vec<usize> = order.iter().map(|&i| self.slots[i].reqs.len()).collect();
        let total: usize = counts_sorted.iter().sum();
        let mut planes = vec![0u8; total * PLANE_LEN];
        let mut glob = vec![0f32; total * GLOBALS];
        let mut nets = Vec::with_capacity(total);
        self.offsets = vec![0; n];
        let mut o = 0;
        for (&i, &c) in order.iter().zip(counts_sorted.iter()) {
            self.offsets[i] = o;
            o += c;
            nets.extend(self.slots[i].reqs.iter().map(|r| r.net));
        }
        let counts = counts_sorted;
        {
            let mut ps: Vec<&mut [u8]> = Vec::with_capacity(counts.len());
            let mut gs: Vec<&mut [f32]> = Vec::with_capacity(counts.len());
            let mut pr = &mut planes[..];
            let mut gr = &mut glob[..];
            for &c in &counts {
                let (a, b) = pr.split_at_mut(c * PLANE_LEN);
                ps.push(a);
                pr = b;
                let (a, b) = gr.split_at_mut(c * GLOBALS);
                gs.push(a);
                gr = b;
            }
            let mut slot_refs: Vec<Option<&Slot>> = vec![None; n];
            let _ = &mut slot_refs;
            let ordered: Vec<&Slot> = order.iter().map(|&i| &self.slots[i]).collect();
            ordered
                .into_par_iter()
                .zip(ps.into_par_iter())
                .zip(gs.into_par_iter())
                .for_each(|((s, p), g)| s.encode_views(p, g));
        }
        Prepared { planes, glob, nets }
    }

    pub fn apply(&mut self, logits: &[f32], values: &[f32]) {
        let cfg = &self.cfg;
        let offs = &self.offsets;
        self.slots.par_iter_mut().enumerate().for_each(|(k, s)| {
            let o = offs[k];
            let n = s.reqs.len();
            if n == 0 {
                return;
            }
            let noise = cfg.noise;
            s.apply(cfg, noise, &logits[o * 3..(o + n) * 3], &values[o * 4..(o + n) * 4]);
        });
    }

    pub fn drain_samples(&mut self) -> Vec<Sample> {
        let mut v = vec![];
        for s in self.slots.iter_mut() {
            v.append(&mut s.out_samples);
        }
        self.samples_done += v.len() as u64;
        v
    }

    pub fn drain_results(&mut self) -> Vec<GameResult> {
        let mut v = vec![];
        for s in self.slots.iter_mut() {
            v.append(&mut s.out_results);
        }
        self.games_done += v.len() as u64;
        v
    }
}

/// Play `n_games` all-scripted 4-player games and return imitation samples
/// (policy = the scripted move, value = the real outcome).
pub fn scripted_games(n_games: usize, seed: u64, temp: f32, every: usize) -> Vec<Sample> {
    (0..n_games)
        .into_par_iter()
        .flat_map_iter(|gi| {
            let mut rng = Rng::new(seed ^ (gi as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            let mut g = Game::new_standard(4, &mut rng);
            let styles: Vec<scripted::Style> = (0..4).map(|_| scripted::style_from(rng.below(3) as u8)).collect();
            let mut recs: Vec<(Game, u8, usize)> = vec![];
            while !g.is_over() && g.turn < 1000 {
                let mut moves = [Dir::Up; 4];
                let rec = rng.below(every.max(1) as u32) == 0;
                for i in 0..4 {
                    if !g.snakes[i].alive() {
                        continue;
                    }
                    let a = scripted::choose(&g, i, styles[i], temp, &mut rng);
                    if rec {
                        recs.push((g.clone(), i as u8, a));
                    }
                    moves[i] = rel_to_abs(g.snakes[i].heading(), a);
                }
                g.step(&moves, Some(&mut rng));
            }
            let scores: Vec<f32> = (0..4).map(|i| g.score(i)).collect();
            recs.into_iter()
                .map(|(st, me, a)| {
                    let order = value_order(&st, me as usize);
                    let mut value = [0f32; 4];
                    for k in 0..4 {
                        if order[k] != usize::MAX {
                            value[k] = scores[order[k]];
                        }
                    }
                    let mut policy = [0f32; 3];
                    policy[a] = 1.0;
                    Sample { game: st, me, policy, value }
                })
                .collect::<Vec<_>>()
        })
        .collect()
}
