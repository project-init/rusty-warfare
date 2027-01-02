//! Numerical boundaries for the two passes of the foot controller.
#![allow(clippy::unwrap_used)]

use rw_sim::limbs::{LimbState, Pose, Rig, RigDefinition, prediction};

fn bake(src: &str) -> Result<Rig, String> {
    toml::from_str::<RigDefinition>(src)
        .map_err(|e| e.to_string())?
        .bake()
}

fn advance(state: &mut LimbState, rig: &Rig, pose: Pose, delta: f32) {
    state.advance(rig, pose, delta, |_, _| false);
}

fn close(a: f32, b: f32) {
    assert!((a - b).abs() < 0.01, "{a} vs {b}");
}

#[test]
fn sparse_copies_resolve_before_tracks_and_keep_families_separate() {
    let rig = bake(
        r#"
        limbs.arm20 = {copy_from = 2, x = 20.0}
        limbs.leg4 = {copy_from = 1, x = 4.0, neighbors = ["arm20"]}
        limbs.arm2 = {x = 2.0, y = 12.0}
        limbs.leg1 = {x = 1.0, y = 11.0}
    "#,
    )
    .unwrap();
    assert_eq!(rig.limbs().len(), 4);
    for (l, [x, y]) in rig
        .limbs()
        .iter()
        .zip([[1., 11.], [4., 11.], [2., 12.], [20., 12.]])
    {
        close(l.offset[0], x);
        close(l.offset[1], y);
    }
    assert_eq!(rig.limbs()[1].neighbors, [3]);
    assert!(rig.limbs()[..2].iter().all(|l| !l.locked && l.explode));
    assert!(rig.limbs()[2..].iter().all(|l| l.locked && !l.explode));
    for bad in [
        "limbs.leg4 = {copy_from=3}",
        "limbs.leg4 = {copy_from=5}\nlimbs.leg5={}",
        "limbs.arm4 = {copy_from=4}",
        "limbs.leg21 = {}",
        "limbs.leg0 = {}",
        "limbs.leg2={neighbors=['arm1']}",
        "clips=[{trigger='idle',duration=1.0,tracks=[{target='leg2',axis='x',from=1.0,to=2.0}]}]",
        "clips=[{trigger='construction',duration=1.0,tracks=[]},{trigger='construction_progress',duration=1.0,tracks=[]}]",
    ] {
        assert!(bake(bad).is_err(), "{bad}");
    }
}

#[test]
fn suppression_uses_the_promoted_float_and_allows_zero_delta_refresh() {
    let rig = bake("limbs.leg1={}").unwrap();
    let mut state = LimbState {
        suppression: 0.3,
        ..LimbState::default()
    };
    let pose = Pose::default();
    advance(&mut state, &rig, pose, 1.);
    assert!(state.feet.is_empty());
    state.attachment_suppressed = true;
    advance(&mut state, &rig, pose, 0.);
    assert!(state.feet.is_empty());
    state.attachment_suppressed = false;
    advance(&mut state, &rig, pose, 0.);
    assert_eq!(state.feet.len(), 1);
    state.suppression = 0.3_f32.next_down();
    advance(
        &mut state,
        &rig,
        Pose {
            center: [2., 0.],
            ..pose
        },
        1.,
    );
    close(state.feet[0].pos[0], -2.);
}

#[test]
fn translation_rotation_and_height_preserve_planted_contacts() {
    let rig = bake(
        r"
        limbs.leg1={y=10.0,absolute_height=true,spin_rate=3.0,hold=50.0}
        limbs.leg2={hidden=true,spin_rate=3.0}
        limbs.arm1={y=10.0}
    ",
    )
    .unwrap();
    let mut state = LimbState::default();
    let pose = Pose::default();
    advance(&mut state, &rig, pose, 0.);
    state.feet[0].spin = 359.;
    let next = Pose {
        center: [3., 0.],
        height: 2.,
        heading: 90.,
        ..pose
    };
    advance(&mut state, &rig, next, 1.);
    close(state.feet[0].pos[0], 7.);
    close(state.feet[0].spin, 2.);
    close(state.feet[0].height, -2.);
    close(state.feet[1].spin, 0.);
    close(state.feet[2].pos[0], 0.);
    close(state.feet[2].pos[1], 10.);
    close(state.feet[2].direction, 90.);
    advance(&mut state, &rig, Pose { height: 3., ..next }, 1.);
    close(state.feet[0].pos[0], 7.);
    close(state.feet[0].height, -3.);
}

#[test]
fn compression_precedes_prediction_and_ties_favor_first_unlocked_foot() {
    for (v, m) in [
        ([0., 0.], 0.),
        ([0.125, 0.], 3.75),
        ([0.25, 0.], 15.),
        ([0., 1.], 15.),
    ] {
        let [x, y] = prediction(v);
        close(x.hypot(y), m);
    }
    let rig = bake("limbs.leg1={y=10.0}\nlimbs.leg2={copy_from=1}\nlimbs.arm1={y=10.0}").unwrap();
    let mut state = LimbState::default();
    let pose = Pose {
        predicted: [0.25, 0.0],
        ..Pose::default()
    };
    advance(&mut state, &rig, pose, 0.);
    assert!(state.feet[0].moving && !state.feet[1].moving);
    close(state.feet[0].pos[0], 10.);
    close(state.feet[0].target[0], 25.);
    close(state.feet[2].target[0], 10.);
    state.feet[0].compressed = true;
    advance(&mut state, &rig, pose, 0.);
    close(state.feet[0].pos[0], 6.);
    close(state.feet[0].height, -3.);
    let encoded = postcard::to_stdvec(&state).unwrap();
    let mut restored: LimbState = postcard::from_bytes(&encoded).unwrap();
    for _ in 0..24 {
        advance(&mut state, &rig, pose, 1.);
        advance(&mut restored, &rig, pose, 1.);
        assert_eq!(
            postcard::to_stdvec(&state).unwrap(),
            postcard::to_stdvec(&restored).unwrap()
        );
    }
}

#[test]
fn strict_radial_clamp_height_gate_and_far_reset() {
    let rig = bake("limbs.leg1={hard_limit=20.0,hold=20.0}").unwrap();
    let pose = Pose::default();
    for (dist, result, moving) in [
        (20., -20., false),
        (21., -20., true),
        (300., -20., true),
        (301., 0., true),
    ] {
        let mut state = LimbState::default();
        advance(&mut state, &rig, pose, 0.);
        advance(
            &mut state,
            &rig,
            Pose {
                center: [dist, 0.],
                ..pose
            },
            0.,
        );
        close(state.feet[0].pos[0], result);
        assert_eq!(state.feet[0].moving, moving);
    }
    let rig = bake("limbs.leg1={hold=4.0}").unwrap();
    for (z, admitted) in [(0.1, true), (0.101, false)] {
        let mut state = LimbState::default();
        advance(&mut state, &rig, pose, 0.);
        state.feet[0].height = z;
        advance(
            &mut state,
            &rig,
            Pose {
                center: [5., 0.],
                ..pose
            },
            0.,
        );
        assert_eq!(state.feet[0].moving, admitted);
    }
}

#[test]
fn neighbors_choose_hold_distance_and_moving_count_respects_capacity() {
    let rig = bake(
        r#"
        limbs.leg1={neighbors=["leg2"],furthest_only=false,hold=4.0,neighbor_hold=8.0,max_moving=2}
        limbs.leg2={hold=25.0}
        limbs.leg3={hold=25.0}
    "#,
    )
    .unwrap();
    for (d, neighbor, other, expected) in [
        (4., false, false, false),
        (6., false, true, true),
        (6., true, false, false),
        (8., true, false, false),
        (9., true, false, true),
        (9., true, true, false),
    ] {
        let mut state = LimbState::default();
        let pose = Pose::default();
        advance(&mut state, &rig, pose, 0.);
        state.feet[1].moving = neighbor;
        state.feet[2].moving = other;
        advance(
            &mut state,
            &rig,
            Pose {
                center: [d, 0.],
                ..pose
            },
            0.,
        );
        assert_eq!(state.feet[0].moving, expected);
    }
}

#[test]
fn warmup_and_lift_precede_travel_and_water_settles_after_one_contact() {
    let rig = bake("limbs.leg1={hold=1.0,warmup=2.0,lift=1.0,height_speed=1.0,speed=3.0}").unwrap();
    for (d, traveling) in [(3., false), (3.01, true)] {
        let mut state = LimbState::default();
        advance(&mut state, &rig, Pose::default(), 0.);
        let pose = Pose {
            center: [d, 0.],
            ..Pose::default()
        };
        for (warmup, z) in [(1., 0.), (2., 0.), (2., 1.), (2., 2.)] {
            advance(&mut state, &rig, pose, 1.);
            close(state.feet[0].warmup, warmup);
            close(state.feet[0].height, z);
            close(state.feet[0].pos[0], -d);
        }
        advance(&mut state, &rig, pose, 1.);
        assert_eq!(state.feet[0].moving, traveling);
        let mut landed = 0;
        for _ in 0..4 {
            state.advance(&rig, pose, 1., |_, _| {
                landed += 1;
                true
            });
        }
        assert_eq!(landed, 1);
        state.feet[0].height = -2.9;
        for _ in 0..3 {
            advance(&mut state, &rig, pose, 1.);
            close(state.feet[0].height, -3.2);
        }
    }
}
