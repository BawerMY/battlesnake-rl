//! Network input: 11 planes of 21x21 centred on the snake's head and rotated so that
//! its heading points "up" (row 9, col 10 is the forward square), plus 5 global numbers.
//!
//! Planes: 0 off-board, 1 my countdown, 2 my tail moves, 3 enemy countdown (max),
//! 4 enemy tail moves (1, or 0.5 if that enemy's head is next to food),
//! 5 enemy heads >= my length, 6 enemy heads < my length,
//! 7 squares a >= enemy head can reach next turn, 8 squares a < enemy head can reach,
//! 9 food, 10 fatal next turn.
//! Globals: my health/100, lowest enemy health/100, clip((me - longest enemy)/10), my length/32, enemies alive/3.

use crate::game::{rel_to_abs, Dir, Game, Pt};

pub const PLANES: usize = 11;
pub const SIDE: usize = 21;
pub const CELLS: usize = SIDE * SIDE;
pub const PLANE_LEN: usize = PLANES * CELLS;
pub const GLOBALS: usize = 5;
pub const C: i32 = 10;
/// Grid cells of the relative moves forward / left / right.
pub const MOVE_CELLS: [usize; 3] = [9 * SIDE + 10, 10 * SIDE + 9, 10 * SIDE + 11];

/// Value slot order for a view: slot 0 = me, then alive enemies longest first, then dead ones.
pub fn value_order(g: &Game, me: usize) -> [usize; 4] {
    let mut order = [usize::MAX; 4];
    order[0] = me;
    let mut others: Vec<usize> = (0..g.n()).filter(|&j| j != me).collect();
    others.sort_by_key(|&j| {
        let s = &g.snakes[j];
        (if s.alive() { 0 } else { 1 }, std::cmp::Reverse(s.len()), j)
    });
    for (k, j) in others.into_iter().enumerate() {
        if k + 1 < 4 {
            order[k + 1] = j;
        }
    }
    order
}

#[inline]
fn to_grid(head: Pt, hd: Dir, p: Pt, mirror: bool) -> Option<usize> {
    let (fx, fy) = hd.delta();
    let (rx_, ry_) = (fy, -fx); // right vector
    let ox = p.x as i32 - head.x as i32;
    let oy = p.y as i32 - head.y as i32;
    let mut rx = ox * rx_ + oy * ry_;
    let ry = ox * fx + oy * fy;
    if mirror {
        rx = -rx;
    }
    let col = C + rx;
    let row = C - ry;
    if col < 0 || row < 0 || col >= SIDE as i32 || row >= SIDE as i32 {
        return None;
    }
    Some(row as usize * SIDE + col as usize)
}

/// Encode the view of snake `me`. `planes` has PLANE_LEN entries, `glob` GLOBALS.
/// Plane values are stored as u8 = value * 64 (exact for k/32 and 0.5); divide by 64 on the GPU.
pub const SCALE: f32 = 64.0;

pub fn encode(g: &Game, me: usize, mirror: bool, planes: &mut [u8], glob: &mut [f32]) {
    debug_assert_eq!(planes.len(), PLANE_LEN);
    for v in planes.iter_mut() {
        *v = 0;
    }
    let s = &g.snakes[me];
    let head = s.head();
    let hd = s.heading();
    let my_len = s.len();
    let (fx, fy) = hd.delta();
    let (rx_, ry_) = (fy, -fx);
    let pl = |k: usize, cell: usize| k * CELLS + cell;

    // plane 0 off-board + plane 10 off-board part
    for row in 0..SIDE as i32 {
        for col in 0..SIDE as i32 {
            let mut rx = col - C;
            let ry = C - row;
            if mirror {
                rx = -rx;
            }
            let bx = head.x as i32 + rx * rx_ + ry * fx;
            let by = head.y as i32 + rx * ry_ + ry * fy;
            if !Pt::new(bx, by).on_board() {
                let cell = row as usize * SIDE + col as usize;
                planes[pl(0, cell)] = 64;
                planes[pl(10, cell)] = 64;
            }
        }
    }

    let mut owner = [-1i8; 121];
    let cd = g.countdowns(&mut owner);
    for (j, o) in g.snakes.iter().enumerate() {
        if !o.alive() {
            continue;
        }
        let l = o.len();
        let mine = j == me;
        let near_food = !mine
            && Dir::ALL.iter().any(|&d| {
                let p = o.head().add(d);
                g.food.contains(&p)
            });
        for (k, p) in o.body.iter().enumerate() {
            let Some(cell) = to_grid(head, hd, *p, mirror) else { continue };
            let t = ((l - k).min(32) * 2) as u8;
            let plane = if mine { 1 } else { 3 };
            if t > planes[pl(plane, cell)] {
                planes[pl(plane, cell)] = t;
            }
        }
        // tail moves (tail countdown 1 => not stacked)
        let tail = *o.body.last().unwrap();
        if cd[tail.idx()] == 1 {
            if let Some(cell) = to_grid(head, hd, tail, mirror) {
                if mine {
                    planes[pl(2, cell)] = 64;
                } else {
                    let v: u8 = if near_food { 32 } else { 64 };
                    if v > planes[pl(4, cell)] {
                        planes[pl(4, cell)] = v;
                    }
                }
            }
        }
        if !mine {
            let big = l >= my_len;
            if let Some(cell) = to_grid(head, hd, o.head(), mirror) {
                planes[pl(if big { 5 } else { 6 }, cell)] = 64;
            }
            for d in Dir::ALL {
                let p = o.head().add(d);
                if !p.on_board() {
                    continue;
                }
                if let Some(cell) = to_grid(head, hd, p, mirror) {
                    planes[pl(if big { 7 } else { 8 }, cell)] = 64;
                }
            }
        }
    }
    for f in &g.food {
        if let Some(cell) = to_grid(head, hd, *f, mirror) {
            planes[pl(9, cell)] = 64;
        }
    }
    for idx in 0..121 {
        if cd[idx] >= 2 {
            let p = Pt::new((idx % 11) as i32, (idx / 11) as i32);
            if let Some(cell) = to_grid(head, hd, p, mirror) {
                planes[pl(10, cell)] = 64;
            }
        }
    }

    // globals
    let mut min_h = 100;
    let mut max_len = 0usize;
    let mut alive_en = 0;
    for (j, o) in g.snakes.iter().enumerate() {
        if j == me || !o.alive() {
            continue;
        }
        alive_en += 1;
        min_h = min_h.min(o.health);
        max_len = max_len.max(o.len());
    }
    if alive_en == 0 {
        min_h = 0;
    }
    glob[0] = s.health as f32 / 100.0;
    glob[1] = min_h as f32 / 100.0;
    glob[2] = ((my_len as f32 - max_len as f32) / 10.0).clamp(-1.0, 1.0);
    glob[3] = (my_len as f32 / 32.0).min(2.0);
    glob[4] = alive_en as f32 / 3.0;
}

/// Legal mask in network order (forward, left, right), swapped for a mirrored view.
pub fn legal_mask(g: &Game, me: usize, mirror: bool) -> [bool; 3] {
    let m = g.legal_rel(me);
    if mirror {
        [m[0], m[2], m[1]]
    } else {
        m
    }
}

/// Map a network action (in possibly mirrored frame) to an absolute move.
pub fn action_to_dir(g: &Game, me: usize, a: usize, mirror: bool) -> Dir {
    let a = if mirror && a > 0 { 3 - a } else { a };
    rel_to_abs(g.snakes[me].heading(), a)
}
