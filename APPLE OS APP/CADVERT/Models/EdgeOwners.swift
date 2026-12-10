import Foundation
import simd

/// Which component of an assembly each edge line belongs to. The engine's mesh tags triangles
/// with their faces but not edges, and an edge has to move with its part.
///
/// An edge's ends are corners of the faces it borders, so they coincide with vertices of its own
/// component. Where parts touch — a lid on its box — they coincide with the other part's too;
/// then it helps that edges come in the same order as components, and that a part has no two
/// edges alike: the second of two identical lines is the next part's.
enum EdgeOwners {
    static func find(in mesh: PartMesh) -> [Int32] {
        mesh.edgePoints.withUnsafeBytes { edgeRaw in
            mesh.edgeSegments.withUnsafeBytes { segmentRaw in
                mesh.positions.withUnsafeBytes { positionRaw in
                    find(mesh, points: edgeRaw.bindMemory(to: Float.self),
                         segments: segmentRaw.bindMemory(to: UInt32.self),
                         positions: positionRaw.bindMemory(to: Float.self))
                }
            }
        }
    }

    /// A run of joined segments: one edge of the part.
    private struct Line {
        var segments: Range<Int>
        var ends: (Int, Int)           // as corners in the grid
        var middle: SIMD3<Float>
    }

    private static func find(_ mesh: PartMesh, points: UnsafeBufferPointer<Float>,
                             segments: UnsafeBufferPointer<UInt32>,
                             positions: UnsafeBufferPointer<Float>) -> [Int32] {
        let count = mesh.edgeSegmentCount
        guard count > 0 else { return [] }
        func point(_ i: UInt32) -> SIMD3<Float> {
            let i = min(Int(i), mesh.edgePointCount - 1) * 3
            return SIMD3(points[i], points[i + 1], points[i + 2])
        }

        let span = simd_length(mesh.size)
        var grid = CornerGrid(origin: mesh.boundsMin, tolerance: max(span * 2e-5, 1e-6))
        var lines: [Line] = []
        var start = 0
        for s in 0 ..< count where s + 1 == count || segments[s * 2 + 1] != segments[(s + 1) * 2] {
            let first = point(segments[start * 2]), last = point(segments[s * 2 + 1])
            lines.append(Line(segments: start ..< s + 1, ends: (grid.add(first), grid.add(last)),
                              middle: middle(of: start ..< s + 1, segments: segments, point: point)))
            start = s + 1
        }

        // The components with a vertex at each corner, in order.
        var owners = [[Int32]](repeating: [], count: grid.corners.count)
        for (c, component) in mesh.components.enumerated() {
            let c = Int32(c)
            for v in component.vertices {
                grid.match(SIMD3(positions[v * 3], positions[v * 3 + 1], positions[v * 3 + 2])) { corner in
                    if owners[corner].last != c { owners[corner].append(c) }
                }
            }
        }

        var out = [Int32](repeating: 0, count: count)
        var current: Int32 = 0
        var seen: [SIMD2<Int32>: [SIMD3<Float>]] = [:]         // the current component's lines so far
        let alike = span * 1.2e-3                              // about how finely curves are sampled
        for line in lines {
            let (a, b) = (owners[line.ends.0], owners[line.ends.1])
            let both = line.ends.0 == line.ends.1 ? a : a.filter(b.contains)
            let pair = SIMD2(Int32(min(line.ends.0, line.ends.1)), Int32(max(line.ends.0, line.ends.1)))
            let repeated = seen[pair]?.contains { simd_distance($0, line.middle) < alike } ?? false

            var owner = current
            if both.contains(current), !repeated {
                owner = current
            } else if let next = both.first(where: { $0 > current }) {
                owner = next
            } else if !both.isEmpty {
                owner = both.contains(current) ? current : both[0]
            } else {
                owner = inside(line, from: current, mesh: mesh, grid: grid) ?? current
            }
            if owner > current { current = owner; seen = [:] }
            if owner == current { seen[pair, default: []].append(line.middle) }
            for s in line.segments { out[s] = owner }
        }
        return out
    }

    /// The point halfway along a line, which is the same whichever way round it is drawn.
    private static func middle(of range: Range<Int>, segments: UnsafeBufferPointer<UInt32>,
                               point: (UInt32) -> SIMD3<Float>) -> SIMD3<Float> {
        let lengths = range.map { simd_distance(point(segments[$0 * 2]), point(segments[$0 * 2 + 1])) }
        var left = lengths.reduce(0, +) / 2
        for (s, length) in zip(range, lengths) {
            if left <= length {
                return simd_mix(point(segments[s * 2]), point(segments[s * 2 + 1]),
                                SIMD3(repeating: length > 0 ? left / length : 0))
            }
            left -= length
        }
        return point(segments[range.lowerBound * 2])
    }

    /// For a line whose ends match no vertex (a loosely made file): the component whose box it is
    /// in, the current one or a later one if it can be.
    private static func inside(_ line: Line, from current: Int32, mesh: PartMesh, grid: CornerGrid) -> Int32? {
        let points = [grid.corners[line.ends.0], grid.corners[line.ends.1], line.middle]
        let slack = SIMD3<Float>(repeating: simd_length(mesh.size) * 1e-3)
        func holds(_ i: Int) -> Bool {
            let c = mesh.components[i], lo = c.boundsMin - slack, hi = c.boundsMax + slack
            return points.allSatisfy { simd_clamp($0, lo, hi) == $0 }
        }
        let all = mesh.components.indices
        return (all.first { $0 >= current && holds($0) } ?? all.first(where: holds)).map(Int32.init)
    }
}

/// Corners kept in a hash of small cells, to find the ones a point coincides with.
private struct CornerGrid {
    private(set) var corners: [SIMD3<Float>] = []
    private let origin: SIMD3<Float>
    private let tolerance: Float
    private let cell: Float
    // An open-addressed table: a cell's key, and the first of its corners in `next`'s chains.
    private var keys = [UInt64](repeating: .max, count: 256)
    private var heads = [Int32](repeating: -1, count: 256)
    private var filled = 0
    private var chain: [(corner: Int32, next: Int32)] = []

    init(origin: SIMD3<Float>, tolerance: Float) {
        cell = tolerance * 8
        self.origin = origin - cell * 0.37          // round numbers then fall inside cells, not between
        self.tolerance = tolerance
    }

    /// The corner at this point, made if there is none.
    mutating func add(_ p: SIMD3<Float>) -> Int {
        var found: Int?
        match(p) { if found == nil { found = $0 } }
        if let found { return found }
        let id = corners.count
        corners.append(p)
        guard (p.x + p.y + p.z).isFinite else { return id }
        // Filed in every cell within reach of it, so that a lookup need only try its own.
        let lo = coordinates(p - tolerance), hi = coordinates(p + tolerance)
        for x in lo.x ... hi.x { for y in lo.y ... hi.y { for z in lo.z ... hi.z {
            let at = slot(for: key(SIMD3(x, y, z)))
            chain.append((Int32(id), heads[at]))
            heads[at] = Int32(chain.count - 1)
        } } }
        return id
    }

    /// Calls *body* with each corner within the tolerance of a point.
    @inline(__always)
    func match(_ p: SIMD3<Float>, _ body: (Int) -> Void) {
        guard (p.x + p.y + p.z).isFinite else { return }
        var link = heads[probe(key(coordinates(p)))]
        while link >= 0 {
            let entry = chain[Int(link)]
            if simd_distance(corners[Int(entry.corner)], p) <= tolerance { body(Int(entry.corner)) }
            link = entry.next
        }
    }

    @inline(__always)
    private func coordinates(_ p: SIMD3<Float>) -> SIMD3<Int32> {
        let c = ((p - origin) / cell).rounded(.down)
        return SIMD3(Int32(clamping: Int(c.x)), Int32(clamping: Int(c.y)), Int32(clamping: Int(c.z)))
    }

    @inline(__always)
    private func key(_ c: SIMD3<Int32>) -> UInt64 {
        func bits(_ v: Int32) -> UInt64 { UInt64(UInt32(bitPattern: v) & 0x1F_FFFF) }
        return bits(c.x) << 42 | bits(c.y) << 21 | bits(c.z)
    }

    @inline(__always)
    private func probe(_ key: UInt64) -> Int {
        let mask = keys.count - 1                   // a power of two
        var at = Int(truncatingIfNeeded: (key &* 0x9E37_79B9_7F4A_7C15) >> 24) & mask
        while keys[at] != .max, keys[at] != key { at = (at + 1) & mask }
        return at
    }

    private mutating func slot(for key: UInt64) -> Int {
        let at = probe(key)
        if keys[at] == key { return at }
        guard filled * 2 < keys.count else {        // half full: double it
            let old = zip(keys, heads).filter { $0.0 != .max }
            keys = [UInt64](repeating: .max, count: keys.count * 2)
            heads = [Int32](repeating: -1, count: keys.count)
            for (key, head) in old {
                let at = probe(key)
                keys[at] = key; heads[at] = head
            }
            return slot(for: key)
        }
        keys[at] = key
        filled += 1
        return at
    }
}
