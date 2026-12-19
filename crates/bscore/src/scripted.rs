//! Hand-written heuristic snakes: used for the imitation head start and as a fixed test field.

use crate::game::{rel_to_abs, Dir, Game, Pt};
use crate::rng::Rng;

#[derive(Clone, Copy, Debug)]
pub enum Style {
    /// Balanced: survive, eat when needed, avoid risky heads.
    Cautious,
    /// Eats whenever it can.
    Greedy,
    /// Hunts shorter snakes' heads.
    Aggressive,
}

fn flood(g: &Game, cd: &[u8; 121], start: Pt, cap: usize) -> usize {
    if !start.on_board() {
        return 0;
    }
    let mut seen = [false; 121];
    let mut stack = vec![start];
    seen[start.idx()] = true;
    let mut n = 0;
    while let Some(p) = stack.pop() {
        n += 1;
        if n >= cap {
            return n;
        }
        for d in Dir::ALL {
            let q = p.add(d);
            if !q.on_board() || seen[q.idx()] {
                continue;
            }
            seen[q.idx()] = true;
            if cd[q.idx()] >= 2 {
                continue;
            }
            stack.push(q);
        }
    }
    let _ = g;
    n
}

fn food_dist(g: &Game, cd: &[u8; 121], start: Pt) -> Option<usize> {
    if g.food.is_empty() {
        return None;
    }
    let mut dist = [u16::MAX; 121];
    let mut q = std::collections::VecDeque::new();
    dist[start.idx()] = 0;
    q.push_back(start);
    while let Some(p) = q.pop_front() {
        if g.food.contains(&p) {
            return Some(dist[p.idx()] as usize);
        }
        for d in Dir::ALL {
            let n = p.add(d);
            if !n.on_board() || dist[n.idx()] != u16::MAX || cd[n.idx()] >= 2 {
                continue;
            }
            dist[n.idx()] = dist[p.idx()] + 1;
            q.push_back(n);
        }
    }
    None
}

/// Scores of the 3 relative moves (forward, left, right) for snake `me`.
pub fn scores(g: &Game, me: usize, style: Style) -> [f32; 3] {
    let mut owner = [-1i8; 121];
    let cd = g.countdowns(&mut owner);
    let s = &g.snakes[me];
    let hd = s.heading();
    let my_len = s.len();
    let max_en = g
        .snakes
        .iter()
        .enumerate()
        .filter(|(j, o)| *j != me && o.alive())
        .map(|(_, o)| o.len())
        .max()
        .unwrap_or(0);
    let hungry = match style {
        Style::Greedy => true,
        _ => s.health < 40 || my_len <= max_en + 1,
    };
    let mut out = [0f32; 3];
    for a in 0..3 {
        let p = s.head().add(rel_to_abs(hd, a));
        if !p.on_board() || cd[p.idx()] >= 2 {
            out[a] = -1e6;
            continue;
        }
        let mut sc = 0f32;
        let area = flood(g, &cd, p, 2 * my_len + 10);
        if area < my_len {
            sc -= 1000.0 - area as f32 * 10.0;
        } else {
            sc += area.min(2 * my_len) as f32 * 2.0;
        }
        for (j, o) in g.snakes.iter().enumerate() {
            if j == me || !o.alive() {
                continue;
            }
            let oh = o.head();
            let adj = (oh.x as i32 - p.x as i32).abs() + (oh.y as i32 - p.y as i32).abs() == 1;
            if adj {
                if o.len() >= my_len {
                    sc -= 400.0;
                } else {
                    sc += match style {
                        Style::Aggressive => 120.0,
                        _ => 20.0,
                    };
                }
            }
        }
        if hungry {
            if g.food.contains(&p) {
                sc += 150.0;
            } else if let Some(d) = food_dist(g, &cd, p) {
                sc += 60.0 / (d as f32 + 1.0);
            }
        } else if g.food.contains(&p) && s.health > 80 {
            sc -= 5.0;
        }
        if let Style::Aggressive = style {
            // move toward the nearest shorter head
            let mut best = i32::MAX;
            for (j, o) in g.snakes.iter().enumerate() {
                if j == me || !o.alive() || o.len() >= my_len {
                    continue;
                }
                let d = (o.head().x as i32 - p.x as i32).abs() + (o.head().y as i32 - p.y as i32).abs();
                best = best.min(d);
            }
            if best != i32::MAX {
                sc += 30.0 / (best as f32 + 1.0);
            }
        }
        let c = 5i32;
        sc -= ((p.x as i32 - c).abs() + (p.y as i32 - c).abs()) as f32 * 0.5;
        out[a] = sc;
    }
    out
}

/// Pick a relative move; temperature 0 = greedy, otherwise softmax(scores / temp).
pub fn choose(g: &Game, me: usize, style: Style, temp: f32, rng: &mut Rng) -> usize {
    let sc = scores(g, me, style);
    if temp <= 0.0 {
        let mut b = 0;
        for a in 1..3 {
            if sc[a] > sc[b] {
                b = a;
            }
        }
        return b;
    }
    let m = sc.iter().cloned().fold(f32::MIN, f32::max);
    let w: Vec<f32> = sc.iter().map(|&x| ((x - m) / temp).exp()).collect();
    rng.weighted(&w)
}

pub fn style_from(i: u8) -> Style {
    match i % 3 {
        0 => Style::Cautious,
        1 => Style::Greedy,
        _ => Style::Aggressive,
    }
}
