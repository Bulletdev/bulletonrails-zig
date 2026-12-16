const std = @import("std");
const vec = @import("vec.zig");

pub const Vec = vec.Vec;
pub const Top5 = vec.Top5;
const Block = vec.Block;
const PAIRS = vec.PAIRS;
const I32x8 = vec.I32x8;
const LANES = vec.LANES;
const BLOCK = vec.BLOCK;

pub const MAX_PARTITIONS: usize = 256;
const LEAF_FLAG: u32 = 0xFFFFFFFF;
const PREFETCH_OPTS = std.builtin.PrefetchOptions{ .rw = .read, .locality = 1, .cache = .data };

pub const Node = extern struct {
    aabb_min: Vec,
    aabb_max: Vec,
    left: u32,
    right: u32,
    count: u32,
    label_mask: u8,
    _pad: [3]u8 = .{ 0, 0, 0 },
};

pub const Partition = struct {
    key: u8,
    root: u32,
    count: u32,
    aabb_min: Vec,
    aabb_max: Vec,
};

pub const KdIndex = struct {
    nodes: []const Node,
    blocks: []const Block,
    labels: []const u8,
    orig: []const u32,
    block_off: []const u32,
    partitions: []Partition,
    n_parts: usize,
    n: u32,

    pub fn partitionForKey(self: *const KdIndex, key: u8) ?*const Partition {
        for (self.partitions[0..self.n_parts]) |*p| {
            if (p.key == key) return p;
        }
        return null;
    }
};

pub fn partitionKey(v: *const Vec) u8 {
    var key: u8 = 0;
    if (v[5] >= 0) key |= 1;
    if (v[9] > 0) key |= 2;
    if (v[10] > 0) key |= 4;
    if (v[11] > 0) key |= 8;
    const mcc_q = v[12];
    if (mcc_q <= 2047) {} else if (mcc_q <= 4095) {
        key |= 1 << 4;
    } else if (mcc_q <= 6143) {
        key |= 2 << 4;
    } else {
        key |= 3 << 4;
    }
    if (v[2] > 4096) key |= 1 << 6;
    if (v[8] > 2048) key |= 1 << 7;
    return key;
}

pub fn search(idx: *const KdIndex, q: *const Vec) Top5 {
    var top = Top5{};
    const qp = vec.packQueryPairs(q);
    const qkey = partitionKey(q);

    if (idx.partitionForKey(qkey)) |home| {
        searchPartition(idx, home, q, &qp, &top);
    }

    const fc = top.fraudCount();
    if ((fc == 0 or fc == vec.K) and top.count == vec.K and top.worst() <= 1400 * 1400) return top;

    var part_lb: [MAX_PARTITIONS]struct { lb: i64, idx: u8 } = undefined;
    var n_other: usize = 0;
    for (idx.partitions[0..idx.n_parts]) |*p| {
        if (p.key == qkey) continue;
        if (p.count == 0) continue;
        const lb = aabbLowerBound(q, &p.aabb_min, &p.aabb_max);
        if (lb >= top.worst()) continue;
        part_lb[n_other] = .{ .lb = lb, .idx = p.key };
        n_other += 1;
    }

    std.sort.pdq(@TypeOf(part_lb[0]), part_lb[0..n_other], {}, struct {
        fn f(_: void, a: @TypeOf(part_lb[0]), b: @TypeOf(part_lb[0])) bool {
            return a.lb < b.lb;
        }
    }.f);

    for (part_lb[0..n_other]) |pl| {
        if (pl.lb >= top.worst()) break;
        if (idx.partitionForKey(pl.idx)) |p| {
            searchPartition(idx, p, q, &qp, &top);
        }
    }

    return top;
}

fn searchPartition(idx: *const KdIndex, part: *const Partition, q: *const Vec, qp: *const [PAIRS]I32x8, top: *Top5) void {
    if (part.root == LEAF_FLAG) return;
    var stack: [64]u32 = undefined;
    var sp: usize = 0;
    stack[0] = part.root;
    sp = 1;

    while (sp > 0) {
        sp -= 1;
        const ni = stack[sp];
        const node = &idx.nodes[ni];

        const lb = aabbLowerBound(q, &node.aabb_min, &node.aabb_max);
        if (lb >= top.worst()) continue;

        if (node.left == LEAF_FLAG) {
            const bstart = node.right;
            const bend = bstart + node.count;
            scanBlocks(idx, q, qp, bstart, bend, top);
        } else {
            const left = &idx.nodes[node.left];
            const right = &idx.nodes[node.right];
            const lb_l = aabbLowerBound(q, &left.aabb_min, &left.aabb_max);
            const lb_r = aabbLowerBound(q, &right.aabb_min, &right.aabb_max);

            if (lb_l <= lb_r) {
                if (lb_r < top.worst() and sp < stack.len) {
                    stack[sp] = node.right;
                    sp += 1;
                }
                if (lb_l < top.worst() and sp < stack.len) {
                    stack[sp] = node.left;
                    sp += 1;
                }
            } else {
                if (lb_l < top.worst() and sp < stack.len) {
                    stack[sp] = node.left;
                    sp += 1;
                }
                if (lb_r < top.worst() and sp < stack.len) {
                    stack[sp] = node.right;
                    sp += 1;
                }
            }
        }
    }
}

inline fn scanBlocks(idx: *const KdIndex, q: *const Vec, qp: *const [PAIRS]I32x8, bstart: u32, bend: u32, top: *Top5) void {
    var b: usize = bstart;
    while (b < bend) : (b += 1) {
        if (b + 2 < bend) @prefetch(&idx.blocks[b + 2], PREFETCH_OPTS);
        const d8 = vec.dist8(&idx.blocks[b], qp);
        var mask = vec.candMask(d8, top.dist[vec.K - 1]);
        if (mask == 0) continue;
        const base = b * BLOCK;
        while (mask != 0) {
            const lane: usize = @ctz(mask);
            mask &= mask - 1;
            const o = idx.orig[base + lane];
            if (o == 0xFFFFFFFF) continue;
            const exact = vec.sqdist(q, &vec.unpackLane(&idx.blocks[b], lane));
            if (exact < top.worst() or (exact == top.worst() and o < top.idx[vec.K - 1])) {
                top.consider(exact, o, idx.labels[base + lane]);
            }
        }
    }
}

inline fn aabbLowerBound(q: *const Vec, mn: *const Vec, mx: *const Vec) i64 {
    const vq: @Vector(LANES, i16) = q.*;
    const vmn: @Vector(LANES, i16) = mn.*;
    const vmx: @Vector(LANES, i16) = mx.*;
    const zero: @Vector(LANES, i16) = @splat(0);
    const below = @max(vmn -% vq, zero);
    const above = @max(vq -% vmx, zero);
    const d: @Vector(LANES, i16) = below +% above;
    return vec.sqsum16(d);
}

// --- Builder ---

pub const LEAF_SIZE: usize = 256;

const BuildVec = struct {
    v: Vec,
    label: u8,
    orig: u32,
};

pub fn build(alloc: std.mem.Allocator, vectors: []const Vec, labels: []const u8, origs: []const u32) !KdIndex {
    const n: u32 = @intCast(vectors.len);

    var part_vecs: [MAX_PARTITIONS]std.ArrayList(BuildVec) = undefined;
    for (&part_vecs) |*pv| pv.* = .empty;
    defer for (&part_vecs) |*pv| pv.deinit(alloc);

    for (0..n) |i| {
        const key = partitionKey(&vectors[i]);
        try part_vecs[key].append(alloc, .{ .v = vectors[i], .label = labels[i], .orig = origs[i] });
    }

    var nodes: std.ArrayList(Node) = .empty;
    var all_blocks: std.ArrayList(Block) = .empty;
    var all_labels: std.ArrayList(u8) = .empty;
    var all_orig: std.ArrayList(u32) = .empty;
    var partitions: [MAX_PARTITIONS]Partition = undefined;
    var n_parts: usize = 0;

    for (0..MAX_PARTITIONS) |key| {
        const pvecs = part_vecs[key].items;
        if (pvecs.len == 0) continue;

        var aabb_min: Vec = pvecs[0].v;
        var aabb_max: Vec = pvecs[0].v;
        for (pvecs[1..]) |bv| {
            inline for (0..LANES) |d| {
                if (bv.v[d] < aabb_min[d]) aabb_min[d] = bv.v[d];
                if (bv.v[d] > aabb_max[d]) aabb_max[d] = bv.v[d];
            }
        }

        const root = try buildNode(alloc, &nodes, &all_blocks, &all_labels, &all_orig, pvecs);
        partitions[n_parts] = .{
            .key = @intCast(key),
            .root = root,
            .count = @intCast(pvecs.len),
            .aabb_min = aabb_min,
            .aabb_max = aabb_max,
        };
        n_parts += 1;
    }

    const owned_parts = try alloc.alloc(Partition, n_parts);
    @memcpy(owned_parts, partitions[0..n_parts]);

    return .{
        .nodes = try nodes.toOwnedSlice(alloc),
        .blocks = try all_blocks.toOwnedSlice(alloc),
        .labels = try all_labels.toOwnedSlice(alloc),
        .orig = try all_orig.toOwnedSlice(alloc),
        .block_off = &.{},
        .partitions = owned_parts,
        .n_parts = n_parts,
        .n = n,
    };
}

fn buildNode(
    alloc: std.mem.Allocator,
    nodes: *std.ArrayList(Node),
    blocks: *std.ArrayList(Block),
    all_labels: *std.ArrayList(u8),
    all_orig: *std.ArrayList(u32),
    vecs: []BuildVec,
) !u32 {
    var aabb_min: Vec = vecs[0].v;
    var aabb_max: Vec = vecs[0].v;
    var label_mask: u8 = 0;
    for (vecs) |bv| {
        label_mask |= @as(u8, 1) << @intCast(bv.label);
        inline for (0..LANES) |d| {
            if (bv.v[d] < aabb_min[d]) aabb_min[d] = bv.v[d];
            if (bv.v[d] > aabb_max[d]) aabb_max[d] = bv.v[d];
        }
    }

    if (vecs.len <= LEAF_SIZE) {
        const block_start: u32 = @intCast(blocks.items.len);
        const n_blocks = (vecs.len + BLOCK - 1) / BLOCK;

        for (0..n_blocks) |bi| {
            const start = bi * BLOCK;
            const end = @min(start + BLOCK, vecs.len);
            var lane_vecs: [BLOCK]Vec = [_]Vec{[_]i16{0} ** LANES} ** BLOCK;
            for (start..end) |j| lane_vecs[j - start] = vecs[j].v;
            try blocks.append(alloc, vec.packBlock(&lane_vecs));

            for (0..BLOCK) |j| {
                if (start + j < end) {
                    try all_labels.append(alloc, vecs[start + j].label);
                    try all_orig.append(alloc, vecs[start + j].orig);
                } else {
                    try all_labels.append(alloc, 0);
                    try all_orig.append(alloc, 0xFFFFFFFF);
                }
            }
        }

        const ni: u32 = @intCast(nodes.items.len);
        try nodes.append(alloc, .{
            .aabb_min = aabb_min,
            .aabb_max = aabb_max,
            .left = LEAF_FLAG,
            .right = block_start,
            .count = @intCast(n_blocks),
            .label_mask = label_mask,
        });
        return ni;
    }

    var best_dim: usize = 0;
    var best_spread: i32 = 0;
    inline for (0..vec.DIM) |d| {
        const spread: i32 = @as(i32, aabb_max[d]) - @as(i32, aabb_min[d]);
        if (spread > best_spread) {
            best_spread = spread;
            best_dim = d;
        }
    }

    const mid = vecs.len / 2;
    std.sort.pdq(BuildVec, vecs, best_dim, struct {
        fn f(dim: usize, a: BuildVec, b: BuildVec) bool {
            return a.v[dim] < b.v[dim];
        }
    }.f);

    const ni: u32 = @intCast(nodes.items.len);
    try nodes.append(alloc, .{
        .aabb_min = aabb_min,
        .aabb_max = aabb_max,
        .left = 0,
        .right = 0,
        .count = @intCast(vecs.len),
        .label_mask = label_mask,
    });

    const left = try buildNode(alloc, nodes, blocks, all_labels, all_orig, vecs[0..mid]);
    const right = try buildNode(alloc, nodes, blocks, all_labels, all_orig, vecs[mid..]);

    nodes.items[ni].left = left;
    nodes.items[ni].right = right;

    return ni;
}

test "partitionKey basic" {
    var v: Vec = [_]i16{0} ** LANES;
    v[5] = vec.SENTINEL;
    try std.testing.expectEqual(@as(u8, 0), partitionKey(&v));

    v[5] = 100;
    try std.testing.expectEqual(@as(u8, 1), partitionKey(&v));

    v[9] = 10000;
    try std.testing.expectEqual(@as(u8, 3), partitionKey(&v));
}

test "build and search small" {
    const alloc = std.testing.allocator;
    var vectors: [20]Vec = undefined;
    var labels: [20]u8 = undefined;
    var origs: [20]u32 = undefined;

    for (0..20) |i| {
        vectors[i] = [_]i16{0} ** LANES;
        vectors[i][0] = @intCast(i * 500);
        labels[i] = if (i < 10) 0 else 1;
        origs[i] = @intCast(i);
    }

    var idx = try build(alloc, &vectors, &labels, &origs);
    defer {
        alloc.free(idx.nodes);
        alloc.free(idx.blocks);
        alloc.free(idx.labels);
        alloc.free(idx.orig);
        alloc.free(idx.partitions);
    }

    var query: Vec = [_]i16{0} ** LANES;
    query[0] = 250;
    const top = search(&idx, &query);
    try std.testing.expect(top.count == 5);
    try std.testing.expect(top.dist[0] <= top.dist[4]);
}
