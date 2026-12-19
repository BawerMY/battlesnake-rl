use crate::encode::*;
use crate::game::*;
use crate::pool::*;
use crate::rng::Rng;

fn snake(body: &[(i32, i32)], health: i32) -> Snake {
    Snake { body: body.iter().map(|&(x, y)| Pt::new(x, y)).collect(), health, elim_turn: None }
}

#[test]
fn eat_grows_and_heals() {
    let mut g = Game { snakes: vec![snake(&[(5, 5), (5, 4), (5, 3)], 10)], food: vec![Pt::new(5, 6)], turn: 0 };
    g.step(&[Dir::Up], None);
    assert_eq!(g.snakes[0].health, 100);
    assert_eq!(g.snakes[0].len(), 4);
    assert!(g.food.is_empty());
    assert_eq!(g.snakes[0].body[3], g.snakes[0].body[2]);
}

#[test]
fn starve_with_last_health() {
    let mut g = Game { snakes: vec![snake(&[(5, 5), (5, 4), (5, 3)], 1), snake(&[(1, 1), (1, 2), (1, 3)], 50)], food: vec![], turn: 0 };
    g.step(&[Dir::Up, Dir::Down], None);
    assert!(!g.snakes[0].alive());
    assert!(g.snakes[1].alive());
}

#[test]
fn food_at_one_health_saves() {
    let mut g = Game { snakes: vec![snake(&[(5, 5), (5, 4), (5, 3)], 1)], food: vec![Pt::new(5, 6)], turn: 0 };
    g.step(&[Dir::Up], None);
    assert!(g.snakes[0].alive());
}

#[test]
fn head_to_head_longer_wins_equal_both_die() {
    let mut g = Game {
        snakes: vec![snake(&[(4, 5), (3, 5), (2, 5), (1, 5)], 90), snake(&[(6, 5), (7, 5), (8, 5)], 90)],
        food: vec![],
        turn: 0,
    };
    g.step(&[Dir::Right, Dir::Left], None);
    assert!(g.snakes[0].alive());
    assert!(!g.snakes[1].alive());
    let mut g = Game {
        snakes: vec![snake(&[(4, 5), (3, 5), (2, 5)], 90), snake(&[(6, 5), (7, 5), (8, 5)], 90)],
        food: vec![],
        turn: 0,
    };
    g.step(&[Dir::Right, Dir::Left], None);
    assert!(!g.snakes[0].alive() && !g.snakes[1].alive());
}

#[test]
fn tail_chase_is_safe_but_not_after_eating() {
    // square loop of length 4: head follows its own tail
    let mut g = Game { snakes: vec![snake(&[(5, 5), (6, 5), (6, 4), (5, 4)], 90)], food: vec![], turn: 0 };
    g.step(&[Dir::Down], None);
    assert!(g.snakes[0].alive());
    let mut g = Game { snakes: vec![snake(&[(5, 5), (6, 5), (6, 4), (5, 4), (5, 4)], 90)], food: vec![], turn: 0 };
    g.step(&[Dir::Down], None);
    assert!(!g.snakes[0].alive());
}

#[test]
fn walls_and_bodies() {
    let mut g = Game {
        snakes: vec![snake(&[(0, 5), (1, 5), (2, 5)], 90), snake(&[(5, 6), (5, 5), (5, 4)], 90), snake(&[(4, 5), (3, 5), (3, 4)], 90)],
        food: vec![],
        turn: 0,
    };
    g.step(&[Dir::Left, Dir::Up, Dir::Right], None);
    assert!(!g.snakes[0].alive(), "wall");
    assert!(g.snakes[1].alive());
    assert!(!g.snakes[2].alive(), "ran into body");
}

#[test]
fn scores_rank_ties() {
    let mut g = Game::new_standard(4, &mut Rng::new(1));
    g.snakes[0].elim_turn = Some(5);
    g.snakes[1].elim_turn = Some(9);
    g.snakes[2].elim_turn = Some(9);
    assert!((g.score(3) - 1.0).abs() < 1e-6);
    assert!((g.score(0) + 1.0).abs() < 1e-6);
    assert!((g.score(1) - 0.0).abs() < 1e-6);
    let tot: f32 = (0..4).map(|i| g.score(i)).sum();
    assert!(tot.abs() < 1e-5);
}

#[test]
fn standard_start() {
    for seed in 0..50 {
        let g = Game::new_standard(4, &mut Rng::new(seed));
        assert_eq!(g.snakes.len(), 4);
        assert_eq!(g.food.len(), 5);
        for s in &g.snakes {
            assert_eq!(s.len(), 3);
        }
    }
}

#[test]
fn encode_forward_is_up() {
    // heading right: the square to the right of the head is "forward"
    let g = Game {
        snakes: vec![snake(&[(5, 5), (4, 5), (3, 5)], 90), snake(&[(9, 9), (9, 8), (9, 7)], 90)],
        food: vec![Pt::new(6, 5), Pt::new(5, 6)],
        turn: 3,
    };
    let mut pl = vec![0u8; PLANE_LEN];
    let mut gl = vec![0f32; GLOBALS];
    encode(&g, 0, false, &mut pl, &mut gl);
    assert_eq!(pl[9 * CELLS + MOVE_CELLS[0]], 64, "food ahead");
    assert_eq!(pl[9 * CELLS + MOVE_CELLS[1]], 64, "food on the left (y+1 when heading right)");
    assert_eq!(pl[1 * CELLS + 10 * SIDE + 10], 6, "my head countdown");
    // mirrored: food on the left moves to the right
    encode(&g, 0, true, &mut pl, &mut gl);
    assert_eq!(pl[9 * CELLS + MOVE_CELLS[2]], 64);
    // off-board: head at x=5, 5 squares ahead is x=10 (on board), 6 ahead off-board
    encode(&g, 0, false, &mut pl, &mut gl);
    assert_eq!(pl[0 * CELLS + (10 - 5) * SIDE + 10], 0);
    assert_eq!(pl[0 * CELLS + (10 - 6) * SIDE + 10], 64);
    assert!((gl[0] - 0.9).abs() < 1e-6);
}

#[test]
fn pool_runs_with_uniform_net() {
    let cfg = PoolCfg { sims_full: 8, sims_fast: 4, p_old: 0.5, ..Default::default() };
    let mut pool = Pool::new(16, 7, cfg, true);
    let mut games = 0;
    for _ in 0..4000 {
        let prep = pool.prepare();
        let m = prep.nets.len();
        let logits = vec![0f32; m * 3];
        let values = vec![0f32; m * 4];
        pool.apply(&logits, &values);
        games += pool.drain_results().len();
        let _ = pool.drain_samples();
        if games >= 20 {
            break;
        }
    }
    assert!(games >= 20, "only {games} games finished");
}

#[test]
fn scripted_games_produce_samples() {
    let v = scripted_games(20, 3, 10.0, 1);
    assert!(v.len() > 500, "{} samples", v.len());
    // scripted snakes should survive a while on average
    let mut cfg = PoolCfg::default();
    cfg.lineup = Some(vec![100, 101, 102, 100]);
    let _ = cfg;
}
