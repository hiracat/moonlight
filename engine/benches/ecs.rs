//! ECS benchmarks (criterion). Port of the old `#[test] fn benchmark()`.
//!
//! Setup lives in `benches/ecs.rs`; needs in Cargo.toml:
//!
//!   [dev-dependencies]
//!   criterion = "0.5"
//!
//!   [[bench]]
//!   name = "ecs"
//!   harness = false
//!
//! Run with `cargo bench` (or `cargo bench -- query_mut` to filter).

use std::{f64::consts::PI, hint::black_box};

use criterion::{BatchSize, BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use moonlight::ecs::{EntityId, Opt, OptM, Req, ReqM, World};

const SCALES: [usize; 3] = [1_000, 10_000, 100_000];

/// World with `n` entities, each having (f64,u32), [f64;16], &str,
/// and every other one (by spawn order) also an i64.
/// Also returns the ids, since `EntityId`'s inner value is private.
fn build_world(n: usize) -> (World, Vec<EntityId>) {
    let mut world = World::init();
    let mut ids = Vec::with_capacity(n);
    for i in 0..n {
        let e = world.spawn_unnamed();
        world.add(e, (PI, 1u32)).unwrap();
        world.add(e, [1.0f64; 16]).unwrap();
        world.add(e, "hello").unwrap();
        if i % 2 == 0 {
            world.add(e, 123i64).unwrap();
        }
        ids.push(e);
    }
    (world, ids)
}

/// Spawn n entities and add 3 components to each.
fn bench_spawn_add(c: &mut Criterion) {
    let mut group = c.benchmark_group("spawn_add_3_comps");
    for &n in &SCALES {
        group.throughput(Throughput::Elements(n as u64));
        group.bench_with_input(BenchmarkId::from_parameter(n), &n, |b, &n| {
            b.iter(|| {
                let mut world = World::init();
                for _ in 0..n {
                    let e = world.spawn_unnamed();
                    world.add(e, (PI, 42u32)).unwrap();
                    world.add(e, [1.0f64; 16]).unwrap();
                    world.add(e, "hello").unwrap();
                }
                // returned so the drop happens outside the timed section
                world
            })
        });
    }
    group.finish();
}

/// Read-only query, 3 required components.
fn bench_query_req(c: &mut Criterion) {
    let mut group = c.benchmark_group("query_req3");
    for &n in &SCALES {
        let (world, _) = build_world(n);
        group.throughput(Throughput::Elements(n as u64));
        group.bench_with_input(BenchmarkId::from_parameter(n), &n, |b, _| {
            b.iter(|| {
                let mut sum = 0.0;
                for item in world.query::<(Req<(f64, u32)>, Req<[f64; 16]>, Req<&str>)>() {
                    sum += item.1.1[0];
                }
                black_box(sum)
            })
        });
    }
    group.finish();
}

/// Read-only query, 2 required + 1 optional.
fn bench_query_opt(c: &mut Criterion) {
    let mut group = c.benchmark_group("query_req2_opt1");
    for &n in &SCALES {
        let (world, _) = build_world(n);
        group.throughput(Throughput::Elements(n as u64));
        group.bench_with_input(BenchmarkId::from_parameter(n), &n, |b, _| {
            b.iter(|| {
                let mut sum = 0i64;
                for item in world.query::<(Req<(f64, u32)>, Req<[f64; 16]>, Opt<i64>)>() {
                    sum += *item.1.2.unwrap_or(&0);
                }
                black_box(sum)
            })
        });
    }
    group.finish();
}

/// Mutable query, 3 required components.
fn bench_query_mut_req(c: &mut Criterion) {
    let mut group = c.benchmark_group("query_mut_req3");
    for &n in &SCALES {
        let (mut world, _) = build_world(n);
        group.throughput(Throughput::Elements(n as u64));
        group.bench_with_input(BenchmarkId::from_parameter(n), &n, |b, _| {
            b.iter(|| {
                let mut total = 0usize;
                for (_, (ab, arr, s)) in
                    world.query_mut::<(ReqM<(f64, u32)>, ReqM<[f64; 16]>, ReqM<&str>)>()
                {
                    // additive (not multiplicative) so values never overflow/denormalize
                    // across thousands of iterations
                    arr[0] += 1.0;
                    let _ = ab.1;
                    total += s.len();
                }
                black_box(total)
            })
        });
    }
    group.finish();
}

/// Mutable query, 2 required + 1 optional.
fn bench_query_mut_opt(c: &mut Criterion) {
    let mut group = c.benchmark_group("query_mut_req2_opt1");
    for &n in &SCALES {
        let (mut world, _) = build_world(n);
        group.throughput(Throughput::Elements(n as u64));
        group.bench_with_input(BenchmarkId::from_parameter(n), &n, |b, _| {
            b.iter(|| {
                let mut sum = 0.0f64;
                for (_, (_, arr, opt_i)) in
                    world.query_mut::<(ReqM<(f64, u32)>, ReqM<[f64; 16]>, OptM<i64>)>()
                {
                    if let Some(i) = opt_i {
                        *i = i.wrapping_add(100);
                        sum += *i as f64;
                    }
                    arr[1] += 0.4;
                    sum += arr[2];
                }
                black_box(sum)
            })
        });
    }
    group.finish();
}

/// Remove a component from half the entities.
fn bench_remove_half(c: &mut Criterion) {
    let mut group = c.benchmark_group("remove_i64_from_half");
    for &n in &SCALES {
        group.throughput(Throughput::Elements(n as u64 / 2));
        group.bench_with_input(BenchmarkId::from_parameter(n), &n, |b, &n| {
            b.iter_batched(
                || build_world(n),
                |(mut world, ids)| {
                    for (i, &id) in ids.iter().enumerate() {
                        if i % 2 == 0 {
                            let _ = world.remove::<i64>(id);
                        }
                    }
                    (world, ids)
                },
                BatchSize::LargeInput,
            )
        });
    }
    group.finish();
}

/// Despawn every entity, in reverse order.
fn bench_despawn_all(c: &mut Criterion) {
    let mut group = c.benchmark_group("despawn_all_rev");
    for &n in &SCALES {
        group.throughput(Throughput::Elements(n as u64));
        group.bench_with_input(BenchmarkId::from_parameter(n), &n, |b, &n| {
            b.iter_batched(
                || build_world(n),
                |(mut world, ids)| {
                    for &id in ids.iter().rev() {
                        let _ = world.despawn(id);
                    }
                    (world, ids)
                },
                BatchSize::LargeInput,
            )
        });
    }
    group.finish();
}

criterion_group!(
    name = ecs_benches;
    // the 100k cases are slow; fewer samples keeps total runtime sane
    config = Criterion::default().sample_size(20);
    targets =
        bench_spawn_add,
        bench_query_req,
        bench_query_opt,
        bench_query_mut_req,
        bench_query_mut_opt,
        bench_remove_half,
        bench_despawn_all
);
criterion_main!(ecs_benches);
