//! Standard Battlesnake rules (11x11, no hazards), following the official
//! rules engine: move -> reduce health -> feed -> eliminate -> spawn food.

use crate::rng::Rng;
use serde::{Deserialize, Serialize};

pub const W: i32 = 11;
pub const H: i32 = 11;
pub const MAX_SNAKES: usize = 4;
pub const MAX_HEALTH: i32 = 100;
pub const MIN_FOOD: usize = 1;
pub const FOOD_SPAWN_CHANCE: u32 = 15;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Pt {
    pub x: i8,
    pub y: i8,
}

impl Pt {
    pub fn new(x: i32, y: i32) -> Pt {
        Pt { x: x as i8, y: y as i8 }
    }
    pub fn on_board(self) -> bool {
        self.x >= 0 && (self.x as i32) < W && self.y >= 0 && (self.y as i32) < H
    }
    pub fn add(self, d: Dir) -> Pt {
        let (dx, dy) = d.delta();
        Pt::new(self.x as i32 + dx, self.y as i32 + dy)
    }
    pub fn idx(self) -> usize {
        self.y as usize * W as usize + self.x as usize
    }
}

/// Absolute move. Battlesnake: up = y + 1.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Dir {
    Up,
    Down,
    Left,
    Right,
}

impl Dir {
    pub fn delta(self) -> (i32, i32) {
        match self {
            Dir::Up => (0, 1),
            Dir::Down => (0, -1),
            Dir::Left => (-1, 0),
            Dir::Right => (1, 0),
        }
    }
    pub fn from_delta(dx: i32, dy: i32) -> Option<Dir> {
        match (dx, dy) {
            (0, 1) => Some(Dir::Up),
            (0, -1) => Some(Dir::Down),
            (-1, 0) => Some(Dir::Left),
            (1, 0) => Some(Dir::Right),
            _ => None,
        }
    }
    /// Counter-clockwise turn (relative "left").
    pub fn ccw(self) -> Dir {
        let (dx, dy) = self.delta();
        Dir::from_delta(-dy, dx).unwrap()
    }
    /// Clockwise turn (relative "right").
    pub fn cw(self) -> Dir {
        let (dx, dy) = self.delta();
        Dir::from_delta(dy, -dx).unwrap()
    }
    pub fn name(self) -> &'static str {
        match self {
            Dir::Up => "up",
            Dir::Down => "down",
            Dir::Left => "left",
            Dir::Right => "right",
        }
    }
    pub fn parse(s: &str) -> Option<Dir> {
        match s {
            "up" => Some(Dir::Up),
            "down" => Some(Dir::Down),
            "left" => Some(Dir::Left),
            "right" => Some(Dir::Right),
            _ => None,
        }
    }
    pub const ALL: [Dir; 4] = [Dir::Up, Dir::Down, Dir::Left, Dir::Right];
}

/// Relative actions used by the network: 0 = forward, 1 = left, 2 = right.
pub fn rel_to_abs(heading: Dir, a: usize) -> Dir {
    match a {
        0 => heading,
        1 => heading.ccw(),
        _ => heading.cw(),
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Snake {
    /// body[0] is the head.
    pub body: Vec<Pt>,
    pub health: i32,
    /// Turn on which the snake was eliminated (None = alive).
    pub elim_turn: Option<u32>,
}

impl Snake {
    pub fn alive(&self) -> bool {
        self.elim_turn.is_none()
    }
    pub fn head(&self) -> Pt {
        self.body[0]
    }
    pub fn len(&self) -> usize {
        self.body.len()
    }
    /// Direction the snake is facing; Up while the body is still stacked.
    pub fn heading(&self) -> Dir {
        if self.body.len() >= 2 {
            let h = self.body[0];
            let n = self.body[1];
            if let Some(d) = Dir::from_delta(h.x as i32 - n.x as i32, h.y as i32 - n.y as i32) {
                return d;
            }
        }
        Dir::Up
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Game {
    pub snakes: Vec<Snake>,
    pub food: Vec<Pt>,
    pub turn: u32,
}

impl Game {
    /// Standard start: 4 corners or 4 cardinal points, food next to each snake and in the centre.
    pub fn new_standard(n: usize, rng: &mut Rng) -> Game {
        assert!(n >= 1 && n <= MAX_SNAKES);
        let (mn, md, mx) = (1, (W - 1) / 2, W - 2);
        let mut corners = vec![Pt::new(mn, mn), Pt::new(mn, mx), Pt::new(mx, mn), Pt::new(mx, mx)];
        let mut cardinals = vec![Pt::new(mn, md), Pt::new(md, mn), Pt::new(md, mx), Pt::new(mx, md)];
        rng.shuffle(&mut corners);
        rng.shuffle(&mut cardinals);
        let starts: Vec<Pt> = if rng.below(2) == 0 {
            corners.iter().chain(cardinals.iter()).cloned().collect()
        } else {
            cardinals.iter().chain(corners.iter()).cloned().collect()
        };
        let snakes: Vec<Snake> = (0..n)
            .map(|i| Snake { body: vec![starts[i]; 3], health: MAX_HEALTH, elim_turn: None })
            .collect();
        let mut g = Game { snakes, food: vec![], turn: 0 };
        // Food: one diagonal to each head, away from the centre and not in a corner.
        let center = Pt::new(md, md);
        for i in 0..n {
            let h = g.snakes[i].head();
            let mut cands = vec![];
            for (dx, dy) in [(-1, -1), (-1, 1), (1, -1), (1, 1)] {
                let p = Pt::new(h.x as i32 + dx, h.y as i32 + dy);
                if !p.on_board() || p == center || g.food.contains(&p) || g.occupied_by_snake(p) {
                    continue;
                }
                let away = (h.x < center.x && p.x < h.x)
                    || (h.x > center.x && p.x > h.x)
                    || (h.y < center.y && p.y < h.y)
                    || (h.y > center.y && p.y > h.y);
                let corner = (p.x == 0 || p.x as i32 == W - 1) && (p.y == 0 || p.y as i32 == H - 1);
                if away && !corner {
                    cands.push(p);
                }
            }
            if !cands.is_empty() {
                let p = cands[rng.below(cands.len() as u32) as usize];
                g.food.push(p);
            }
        }
        if !g.occupied_by_snake(center) && !g.food.contains(&center) {
            g.food.push(center);
        }
        g
    }

    pub fn n(&self) -> usize {
        self.snakes.len()
    }
    pub fn alive_count(&self) -> usize {
        self.snakes.iter().filter(|s| s.alive()).count()
    }
    pub fn is_over(&self) -> bool {
        if self.snakes.len() == 1 {
            self.alive_count() == 0
        } else {
            self.alive_count() <= 1
        }
    }
    pub fn occupied_by_snake(&self, p: Pt) -> bool {
        self.snakes.iter().any(|s| s.alive() && s.body.contains(&p))
    }

    /// Apply one turn. `moves[i]` is ignored for dead snakes.
    /// With `rng`, food is spawned as in the standard map; without, no food is spawned (search).
    pub fn step(&mut self, moves: &[Dir], rng: Option<&mut Rng>) {
        let turn = self.turn + 1;
        // 1. move
        for (i, s) in self.snakes.iter_mut().enumerate() {
            if !s.alive() {
                continue;
            }
            let nh = s.head().add(moves[i]);
            s.body.pop();
            s.body.insert(0, nh);
        }
        // 2. reduce health
        for s in self.snakes.iter_mut() {
            if s.alive() {
                s.health -= 1;
            }
        }
        // 3. feed
        let mut eaten = vec![false; self.food.len()];
        for s in self.snakes.iter_mut() {
            if !s.alive() {
                continue;
            }
            let h = s.head();
            if let Some(fi) = self.food.iter().position(|&f| f == h) {
                s.health = MAX_HEALTH;
                let tail = *s.body.last().unwrap();
                s.body.push(tail);
                eaten[fi] = true;
            }
        }
        if eaten.iter().any(|&e| e) {
            let mut k = 0;
            self.food.retain(|_| {
                let keep = !eaten[k];
                k += 1;
                keep
            });
        }
        // 4. eliminate: health / bounds first, then collisions against the survivors of that pass.
        let n = self.snakes.len();
        let mut first_pass = vec![false; n];
        for i in 0..n {
            let s = &self.snakes[i];
            if !s.alive() {
                continue;
            }
            if s.health <= 0 || !s.head().on_board() {
                first_pass[i] = true;
            }
        }
        for i in 0..n {
            if first_pass[i] {
                self.snakes[i].elim_turn = Some(turn);
            }
        }
        let mut coll = vec![false; n];
        for i in 0..n {
            let s = &self.snakes[i];
            if !s.alive() {
                continue;
            }
            let h = s.head();
            if s.body[1..].contains(&h) {
                coll[i] = true;
                continue;
            }
            let mut hit = false;
            for j in 0..n {
                if j == i || !self.snakes[j].alive() {
                    continue;
                }
                if self.snakes[j].body[1..].contains(&h) {
                    hit = true;
                    break;
                }
            }
            if hit {
                coll[i] = true;
                continue;
            }
            for j in 0..n {
                if j == i || !self.snakes[j].alive() {
                    continue;
                }
                let o = &self.snakes[j];
                if o.head() == h && s.len() <= o.len() {
                    coll[i] = true;
                    break;
                }
            }
        }
        for i in 0..n {
            if coll[i] {
                self.snakes[i].elim_turn = Some(turn);
            }
        }
        self.turn = turn;
        // 5. spawn food
        if let Some(rng) = rng {
            if self.food.len() < MIN_FOOD {
                let k = MIN_FOOD - self.food.len();
                self.spawn_food(k, rng);
            } else if rng.below(100) < FOOD_SPAWN_CHANCE {
                self.spawn_food(1, rng);
            }
        }
    }

    fn spawn_food(&mut self, k: usize, rng: &mut Rng) {
        let mut free = vec![];
        for y in 0..H {
            for x in 0..W {
                let p = Pt::new(x, y);
                if !self.food.contains(&p) && !self.occupied_by_snake(p) {
                    free.push(p);
                }
            }
        }
        for _ in 0..k {
            if free.is_empty() {
                return;
            }
            let i = rng.below(free.len() as u32) as usize;
            self.food.push(free.swap_remove(i));
        }
    }

    /// Final (or provisional) score in [-1, 1] for snake i by finishing place, ties averaged.
    /// Alive snakes are treated as sharing the best remaining places.
    pub fn score(&self, i: usize) -> f32 {
        let n = self.snakes.len();
        if n <= 1 {
            return if self.snakes[i].alive() { 1.0 } else { -1.0 };
        }
        let key = |s: &Snake| -> u32 { s.elim_turn.unwrap_or(u32::MAX) };
        let mine = key(&self.snakes[i]);
        let better = self.snakes.iter().filter(|s| key(s) > mine).count();
        let same = self.snakes.iter().filter(|s| key(s) == mine).count();
        // places better+1 ..= better+same, averaged
        let mut tot = 0.0;
        for p in (better + 1)..=(better + same) {
            tot += 1.0 - 2.0 * (p as f32 - 1.0) / (n as f32 - 1.0);
        }
        tot / same as f32
    }

    /// Countdown grid: turns until each cell is free, max over all snake segments (0 = free).
    pub fn countdowns(&self, owner: &mut [i8; 121]) -> [u8; 121] {
        let mut cd = [0u8; 121];
        for o in owner.iter_mut() {
            *o = -1;
        }
        for (si, s) in self.snakes.iter().enumerate() {
            if !s.alive() {
                continue;
            }
            let l = s.len();
            for (k, p) in s.body.iter().enumerate() {
                if !p.on_board() {
                    continue;
                }
                let t = (l - k) as u8;
                let c = &mut cd[p.idx()];
                if t > *c {
                    *c = t;
                    owner[p.idx()] = si as i8;
                }
            }
        }
        cd
    }

    /// Relative actions (forward, left, right) that are not certain death for snake i.
    pub fn legal_rel(&self, i: usize) -> [bool; 3] {
        let mut owner = [-1i8; 121];
        let cd = self.countdowns(&mut owner);
        self.legal_rel_with(i, &cd)
    }

    pub fn legal_rel_with(&self, i: usize, cd: &[u8; 121]) -> [bool; 3] {
        let s = &self.snakes[i];
        let hd = s.heading();
        let mut out = [false; 3];
        for a in 0..3 {
            let p = s.head().add(rel_to_abs(hd, a));
            out[a] = p.on_board() && cd[p.idx()] <= 1;
        }
        if !out.iter().any(|&b| b) {
            out = [true; 3];
        }
        out
    }
}
