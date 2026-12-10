import Foundation
import simd

/// Where each component of an assembly goes when it is pulled apart.
///
/// Parts move away from the assembly's centre. That alone leaves a pin inside its hinge and a
/// bearing inside its block, so a part that sits in another is also drawn out of it, the way it
/// would come out: a screw head first, a shaft along its length, a ring or a lid along its axis.
enum ExplodedView {
    /// Past this many kinds of part, drawing each out of the next makes a line too long to see:
    /// they only move away from the centre.
    private static let mostDrawnOut = 40

    /// The full distance each component moves, in component order.
    static func offsets(for mesh: PartMesh) -> [SIMD3<Float>] {
        let center = mesh.center
        var units = self.units(of: mesh)
        guard units.count <= mostDrawnOut * 4, Set(units.map(\.name)).count <= mostDrawnOut else {
            return mesh.components.map { $0.center - center }
        }
        findHosts(&units)

        let reach = mesh.radius * 2
        let gap = reach * min(0.14, 0.7 / Float(units.count))
        // Parts that sit in nothing first, from the middle out; then what comes out of them.
        let order = units.indices.sorted { a, b in
            let (u, v) = (units[a], units[b])
            if (u.host == nil) != (v.host == nil) { return u.host == nil }
            let (du, dv) = (u.depth(from: center), v.depth(from: center))
            return abs(du - dv) > reach * 1e-3 ? du < dv : u.volume > v.volume
        }
        var placed: [Int] = []
        for i in order {
            // It starts out wherever the part it sits in has gone (that one sits in none, so it is placed).
            var base = i
            while let host = units[base].host { base = host }
            var offset = base == i ? units[i].center - center : units[base].offset
            if let pull = units[i].pull {
                let ways = units[i].signed || units[i].host == nil ? [pull] : [pull, -pull]
                offset += ways.map { way in
                    way * clearance(units[i], moved: offset, along: way, past: placed.map { units[$0] }, gap: gap)
                }.min { simd_length($0) < simd_length($1) }!
            }
            units[i].offset = offset
            placed.append(i)
        }

        var out = [SIMD3<Float>](repeating: .zero, count: mesh.components.count)
        for u in units { for c in u.components { out[c] = u.offset } }
        // A row of one part's copies moves as one, and spreads a little about its own middle.
        for u in units where u.components.count > 1 {
            for c in u.components { out[c] += (mesh.components[c].center - u.center) * 0.25 }
        }
        return out
    }

    /// What moves together: one component — or a ring of them (the balls of a bearing) about a
    /// common middle.
    private struct Unit {
        var name: String
        var components: [Int]
        var lo: SIMD3<Float>, hi: SIMD3<Float>
        /// The way it would be drawn out, if its shape says: `signed` when it can only go one way.
        var pull: SIMD3<Float>?
        var signed = false
        /// The unit it sits in or goes through.
        var host: Int?
        var offset = SIMD3<Float>.zero

        var center: SIMD3<Float> { (lo + hi) / 2 }
        var size: SIMD3<Float> { hi - lo }
        var volume: Float { size.x * size.y * size.z }

        func depth(from origin: SIMD3<Float>) -> Float {
            guard let pull else { return 0 }
            return simd_dot(center - origin, pull) + (signed ? simd_dot(size, abs(pull)) / 2 : 0)
        }
    }

    private static func units(of mesh: PartMesh) -> [Unit] {
        let parts = mesh.components.indices.filter { !mesh.components[$0].triangles.isEmpty }
        var out: [Unit] = []
        for (name, copies) in Dictionary(grouping: parts, by: { mesh.components[$0].name }).sorted(by: { $0.value[0] < $1.value[0] }) {
            let all = copies.map { mesh.components[$0] }
            let lo = all.map(\.boundsMin).reduce(all[0].boundsMin, simd_min)
            let hi = all.map(\.boundsMax).reduce(all[0].boundsMax, simd_max)
            if isRing(all, center: (lo + hi) / 2) {
                out.append(Unit(name: name, components: copies, lo: lo, hi: hi))
            } else {
                out += copies.map { Unit(name: name, components: [$0], lo: mesh.components[$0].boundsMin,
                                         hi: mesh.components[$0].boundsMax) }
            }
        }
        for i in out.indices {
            (out[i].pull, out[i].signed) = pull(of: out[i], in: mesh)
        }
        return out
    }

    /// Whether copies stand round one centre, all the same way from it and near one another.
    private static func isRing(_ copies: [PartMesh.Component], center: SIMD3<Float>) -> Bool {
        guard copies.count >= 5 else { return false }
        let distances = copies.map { simd_distance($0.center, center) }
        guard let near = distances.min(), let far = distances.max(), far > 0, near > far * 0.85 else { return false }
        return 2 * .pi * far / Float(copies.count) < simd_reduce_max(copies[0].size) * 3
    }

    /// The way a part comes out, from its shape: along its length if it is long and round, out of
    /// its plane if it is flat.
    private static func pull(of u: Unit, in mesh: PartMesh) -> (SIMD3<Float>?, Bool) {
        let axes: [SIMD3<Float>] = [SIMD3(1, 0, 0), SIMD3(0, 1, 0), SIMD3(0, 0, 1)]
        let s = [u.size.x, u.size.y, u.size.z]
        let order = (0 ..< 3).sorted { s[$0] < s[$1] }
        let (least, middle, most) = (s[order[0]], s[order[1]], s[order[2]])
        let outward = { (axis: SIMD3<Float>) -> SIMD3<Float> in
            simd_dot(u.center - mesh.center, axis) < -mesh.radius * 0.01 ? -axis : axis
        }
        if least > middle * 0.85, most > middle * 1.15 {              // long and round
            let axis = axes[order[2]]
            if u.components.count == 1, let head = headEnd(of: u.components[0], axis: order[2], in: mesh) {
                return (axis * head, true)
            }
            return (outward(axis), false)
        }
        if least < middle * 0.55 { return (outward(axes[order[0]]), false) }       // flat
        return (nil, false)
    }

    /// Which end of a screw or pin has the head: 1 for the far end, −1 for the near one, nil if
    /// the ends are alike. A head is wider than the rest, so the widest points are all at that end.
    private static func headEnd(of component: Int, axis: Int, in mesh: PartMesh) -> Float? {
        let c = mesh.components[component]
        let (u, v) = ((axis + 1) % 3, (axis + 2) % 3)
        let widest = max(c.size[u], c.size[v]) / 2
        var near: Float = 0, far: Float = 0                         // the widest point in each end
        mesh.positions.withUnsafeBytes { raw in
            let p = raw.bindMemory(to: Float.self)
            for i in c.vertices {
                let at = (p[i * 3 + axis] - c.boundsMin[axis]) / max(c.size[axis], 1e-6)
                let width = hypot(p[i * 3 + u] - c.center[u], p[i * 3 + v] - c.center[v])
                if at < 0.35 { near = max(near, width) } else if at > 0.65 { far = max(far, width) }
            }
        }
        if far > near * 1.15, far > widest * 0.9 { return 1 }
        if near > far * 1.15, near > widest * 0.9 { return -1 }
        return nil
    }

    /// A part sits in the smallest larger part that surrounds it: its middle is inside for most
    /// shapes; a long one need only go through.
    private static func findHosts(_ units: inout [Unit]) {
        for i in units.indices {
            let u = units[i]
            guard let pull = u.pull else { continue }
            let along = abs(pull)
            let hosts = units.indices.filter { j in
                let h = units[j]
                guard j != i, h.name != u.name, h.volume > u.volume * 1.05 else { return false }
                let shared = simd_min(u.hi, h.hi) - simd_max(u.lo, h.lo)
                guard simd_dot(shared, along) > 0 else { return false }
                // How much of it, seen along the way it comes out, is within the other.
                let across = simd_max(shared, .zero) / simd_max(u.size, SIMD3(repeating: 1e-6)) + along
                guard min(across.x, 1) * min(across.y, 1) * min(across.z, 1) >= 0.5 else { return false }
                return u.signed || simd_dot(shared, along) >= simd_dot(u.size, along) * 0.5
                    || (simd_dot(u.center, along) > simd_dot(h.lo, along) && simd_dot(u.center, along) < simd_dot(h.hi, along))
            }
            units[i].host = hosts.min { units[$0].volume < units[$1].volume }
        }
    }

    /// How far a part must go to be clear of those already placed that are in its way.
    private static func clearance(_ u: Unit, moved: SIMD3<Float>, along way: SIMD3<Float>, past placed: [Unit], gap: Float) -> Float {
        let along = abs(way)
        func nearEnd(_ lo: SIMD3<Float>, _ hi: SIMD3<Float>) -> Float { min(simd_dot(lo, way), simd_dot(hi, way)) }
        func farEnd(_ lo: SIMD3<Float>, _ hi: SIMD3<Float>) -> Float { max(simd_dot(lo, way), simd_dot(hi, way)) }
        let start = nearEnd(u.lo + moved, u.hi + moved)
        var clear = start
        for p in placed {
            // In the way: in front of it, seen along the way it goes…
            let lo = simd_max(u.lo + moved, p.lo + p.offset), hi = simd_min(u.hi + moved, p.hi + p.offset)
            let width = (hi - lo) / simd_max(simd_min(u.size, p.size), SIMD3(repeating: 1e-6)) * (1 - along) + along
            guard min(width.x, width.y, width.z) > 0.12 else { continue }
            // …and something it starts in or behind, not a part further out than itself.
            let inside = nearEnd(u.lo, u.hi) < farEnd(p.lo, p.hi) - 1e-4 && farEnd(u.lo, u.hi) > nearEnd(p.lo, p.hi) + 1e-4
            let beyond = simd_dot(p.center - u.center, way) > 0 && !inside
            if beyond { continue }
            clear = max(clear, farEnd(p.lo + p.offset, p.hi + p.offset) + gap)
        }
        return clear - start
    }
}
