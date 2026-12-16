const std = @import("std");
const vec = @import("vec.zig");
const kdtree = @import("kdtree.zig");

const Vec = vec.Vec;
const LANES = vec.LANES;

pub fn main(init: std.process.Init) !void {
    const io = init.io;
    const gpa = init.gpa;

    var it = std.process.Args.Iterator.init(init.minimal.args);
    _ = it.skip();
    const input = it.next() orelse "references.json";
    const output = it.next() orelse "kdindex.bin";

    log("reading {s} ...\n", .{input});
    const data = try std.Io.Dir.cwd().readFileAlloc(io, input, gpa, .limited(1 << 32));
    defer gpa.free(data);

    var vecs: std.ArrayList(Vec) = .empty;
    var labels: std.ArrayList(u8) = .empty;
    try vecs.ensureTotalCapacity(gpa, 3_000_000);
    try labels.ensureTotalCapacity(gpa, 3_000_000);

    try parseRefs(data, &vecs, &labels, gpa);
    const n = vecs.items.len;
    log("parsed {d} reference vectors\n", .{n});
    if (n == 0) return error.NoData;

    const origs = try gpa.alloc(u32, n);
    for (0..n) |i| origs[i] = @intCast(i);

    var part_counts = [_]u32{0} ** kdtree.MAX_PARTITIONS;
    for (vecs.items) |*v| part_counts[kdtree.partitionKey(v)] += 1;
    var n_active: usize = 0;
    for (part_counts) |c| {
        if (c > 0) n_active += 1;
    }
    log("active partitions: {d}\n", .{n_active});

    log("building kd-tree index ...\n", .{});
    const idx = try kdtree.build(gpa, vecs.items, labels.items, origs);

    log("partitions={d} nodes={d} blocks={d}\n", .{ idx.n_parts, idx.nodes.len, idx.blocks.len });

    log("writing {s} ...\n", .{output});
    var file = try std.Io.Dir.cwd().createFile(io, output, .{});
    defer file.close(io);
    var wbuf: [1 << 20]u8 = undefined;
    var fw = file.writer(io, &wbuf);
    try writeKdIndex(&fw.interface, &idx);
    try fw.interface.flush();
    log("done.\n", .{});
}

fn log(comptime fmt: []const u8, args: anytype) void {
    std.debug.print(fmt, args);
}

fn parseRefs(data: []const u8, vecs: *std.ArrayList(Vec), labels: *std.ArrayList(u8), gpa: std.mem.Allocator) !void {
    var p = std.mem.indexOfScalar(u8, data, '[') orelse return error.Malformed;
    while (true) {
        const vstart = std.mem.indexOfScalarPos(u8, data, p + 1, '[') orelse break;
        var q: usize = vstart + 1;
        var v: Vec = [_]i16{0} ** LANES;
        for (0..vec.DIM) |d| {
            v[d] = parseFixed(data, &q);
            while (q < data.len and isWs(data[q])) q += 1;
            if (q < data.len and data[q] == ',') q += 1;
        }
        const lkey = std.mem.indexOfPos(u8, data, q, "\"label\"") orelse break;
        var lp = lkey + 7;
        while (lp < data.len and data[lp] != ':') lp += 1;
        lp += 1;
        while (lp < data.len and isWs(data[lp])) lp += 1;
        if (lp >= data.len or data[lp] != '"') break;
        lp += 1;
        const c = data[lp];
        try vecs.append(gpa, v);
        try labels.append(gpa, if (c == 'f') @as(u8, 1) else 0);
        p = lp;
    }
}

fn isWs(c: u8) bool {
    return c == ' ' or c == '\n' or c == '\r' or c == '\t';
}

fn parseFixed(data: []const u8, q: *usize) i16 {
    var i = q.*;
    while (i < data.len and isWs(data[i])) i += 1;
    var neg = false;
    if (i < data.len and data[i] == '-') {
        neg = true;
        i += 1;
    }
    var intpart: i32 = 0;
    while (i < data.len and data[i] >= '0' and data[i] <= '9') : (i += 1)
        intpart = intpart * 10 + (data[i] - '0');
    var frac: i32 = 0;
    var fdigits: u8 = 0;
    if (i < data.len and data[i] == '.') {
        i += 1;
        while (i < data.len and data[i] >= '0' and data[i] <= '9') : (i += 1) {
            if (fdigits < 4) {
                frac = frac * 10 + (data[i] - '0');
                fdigits += 1;
            }
        }
    }
    while (fdigits < 4) : (fdigits += 1) frac *= 10;
    var val = intpart * 10000 + frac;
    if (neg) val = -val;
    q.* = i;
    return @intCast(val);
}

pub const MAGIC: [4]u8 = .{ 'K', 'D', 'Z', '1' };

inline fn align64(x: usize) usize {
    return (x + 63) & ~@as(usize, 63);
}

fn emitPad(w: anytype, cur: usize, next: usize) !void {
    var pad = next - cur;
    const zeros = [_]u8{0} ** 64;
    while (pad > 0) {
        const chunk = @min(pad, zeros.len);
        try w.writeAll(zeros[0..chunk]);
        pad -= chunk;
    }
}

fn kdLayout(n_parts: usize, n_nodes: usize, n_blocks: usize) struct {
    partitions: usize,
    nodes: usize,
    blocks: usize,
    labels: usize,
    orig: usize,
    total: usize,
} {
    const part_entry = 4 + 4 + 4 + 2 * @sizeOf(Vec);
    var o: usize = align64(20);
    const partitions = o;
    o = align64(o + n_parts * part_entry);
    const nodes = o;
    o = align64(o + n_nodes * @sizeOf(kdtree.Node));
    const blocks = o;
    o = align64(o + n_blocks * @sizeOf(vec.Block));
    const lab = o;
    o = align64(o + n_blocks * vec.BLOCK);
    const orig = o;
    o = align64(o + n_blocks * vec.BLOCK * @sizeOf(u32));
    return .{ .partitions = partitions, .nodes = nodes, .blocks = blocks, .labels = lab, .orig = orig, .total = o };
}

fn writeKdIndex(w: anytype, idx: *const kdtree.KdIndex) !void {
    const lay = kdLayout(idx.n_parts, idx.nodes.len, idx.blocks.len);

    try w.writeAll(&MAGIC);
    try w.writeAll(std.mem.asBytes(&@as(u32, idx.n)));
    try w.writeAll(std.mem.asBytes(&@as(u32, @intCast(idx.n_parts))));
    try w.writeAll(std.mem.asBytes(&@as(u32, @intCast(idx.nodes.len))));
    try w.writeAll(std.mem.asBytes(&@as(u32, @intCast(idx.blocks.len))));
    try emitPad(w, 20, lay.partitions);

    const part_entry = 4 + 4 + 4 + 2 * @sizeOf(Vec);
    var cur: usize = lay.partitions;
    for (idx.partitions[0..idx.n_parts]) |p| {
        try w.writeAll(std.mem.asBytes(&p.key));
        try w.writeAll(&[_]u8{ 0, 0, 0 });
        try w.writeAll(std.mem.asBytes(&p.root));
        try w.writeAll(std.mem.asBytes(&p.count));
        try w.writeAll(std.mem.asBytes(&p.aabb_min));
        try w.writeAll(std.mem.asBytes(&p.aabb_max));
        cur += part_entry;
    }
    try emitPad(w, cur, lay.nodes);

    try w.writeAll(std.mem.sliceAsBytes(idx.nodes));
    try emitPad(w, lay.nodes + idx.nodes.len * @sizeOf(kdtree.Node), lay.blocks);

    try w.writeAll(std.mem.sliceAsBytes(idx.blocks));
    try emitPad(w, lay.blocks + idx.blocks.len * @sizeOf(vec.Block), lay.labels);

    const label_count = idx.blocks.len * vec.BLOCK;
    try w.writeAll(idx.labels[0..label_count]);
    try emitPad(w, lay.labels + label_count, lay.orig);

    try w.writeAll(std.mem.sliceAsBytes(idx.orig[0..label_count]));
    try emitPad(w, lay.orig + label_count * @sizeOf(u32), lay.total);
}

pub fn loadKdIndex(mapped: []align(std.heap.pageSize()) const u8) !kdtree.KdIndex {
    if (mapped.len < 20) return error.TooSmall;
    if (!std.mem.eql(u8, mapped[0..4], &MAGIC)) return error.BadMagic;

    var off: usize = 4;
    const n = readU32(mapped, &off);
    const n_parts = readU32(mapped, &off);
    const n_nodes = readU32(mapped, &off);
    const n_blocks = readU32(mapped, &off);

    const lay = kdLayout(n_parts, n_nodes, n_blocks);
    if (mapped.len < lay.total) return error.IndexTruncated;

    const part_entry = 4 + 4 + 4 + 2 * @sizeOf(Vec);
    const partitions = try std.heap.page_allocator.alloc(kdtree.Partition, n_parts);
    for (0..n_parts) |i| {
        const poff = lay.partitions + i * part_entry;
        const key = mapped[poff];
        partitions[i] = .{
            .key = key,
            .root = std.mem.readInt(u32, mapped[poff + 4 ..][0..4], .little),
            .count = std.mem.readInt(u32, mapped[poff + 8 ..][0..4], .little),
            .aabb_min = @as(*const Vec, @ptrCast(@alignCast(mapped.ptr + poff + 12))).*,
            .aabb_max = @as(*const Vec, @ptrCast(@alignCast(mapped.ptr + poff + 12 + @sizeOf(Vec)))).*,
        };
    }

    const nodes: []const kdtree.Node = @as([*]const kdtree.Node, @ptrCast(@alignCast(mapped.ptr + lay.nodes)))[0..n_nodes];
    const blocks: []const vec.Block = @as([*]const vec.Block, @ptrCast(@alignCast(mapped.ptr + lay.blocks)))[0..n_blocks];

    const label_count = n_blocks * vec.BLOCK;
    const all_labels = mapped[lay.labels .. lay.labels + label_count];
    const all_orig: []const u32 = @as([*]const u32, @ptrCast(@alignCast(mapped.ptr + lay.orig)))[0..label_count];

    return .{
        .nodes = nodes,
        .blocks = blocks,
        .labels = all_labels,
        .orig = all_orig,
        .block_off = &.{},
        .partitions = partitions,
        .n_parts = n_parts,
        .n = n,
    };
}

fn readU32(data: []const u8, off: *usize) u32 {
    const v: *const u32 = @ptrCast(@alignCast(data.ptr + off.*));
    off.* += 4;
    return v.*;
}
