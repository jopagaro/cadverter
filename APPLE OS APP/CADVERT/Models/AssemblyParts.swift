import Foundation
import simd

/// A part's colour, as the engine writes it ("#8aa0b4").
struct PartColor: Hashable {
    var hex: UInt32

    init(hex: UInt32) { self.hex = hex }

    init?(_ text: String?) {
        guard let text, text.hasPrefix("#"), text.count == 7, let value = UInt32(text.dropFirst(), radix: 16) else { return nil }
        hex = value
    }

    /// The colour to show on this background: as given, unless it is so near the background that
    /// the part would be lost in it (black rubber on the dark view, white plastic on the light).
    func shown(dark: Bool) -> UInt32 {
        var rgb = SIMD3(Float((hex >> 16) & 0xFF), Float((hex >> 8) & 0xFF), Float(hex & 0xFF)) / 255
        let luminance = simd_dot(rgb, SIMD3(0.299, 0.587, 0.114))
        if dark, luminance < 0.27 {
            rgb += (1 - rgb) * ((0.27 - luminance) / (1 - luminance))
        } else if !dark, luminance > 0.86 {
            rgb *= 0.86 / luminance
        }
        let v = simd_clamp(rgb * 255, .zero, SIMD3(repeating: 255)).rounded(.toNearestOrEven)
        return UInt32(v.x) << 16 | UInt32(v.y) << 8 | UInt32(v.z)
    }
}

/// A row of an assembly's parts list: one part, and where its copies are in the mesh.
struct AssemblyPart: Identifiable, Equatable {
    var id: Int
    var name: String
    var quantity: Int
    var color: PartColor?
    var material: String?
    /// Its copies, as indices into `PartMesh.components`. Empty until the mesh has loaded.
    var copies: [Int] = []

    /// "Screw, 4 copies, steel" — for VoiceOver.
    var spoken: String {
        ([name] + (quantity == 1 ? [] : ["\(quantity) copies"]) + [material].compactMap { $0 }).joined(separator: ", ")
    }

    /// The parts list from what the engine says is in the assembly, matched by name to the
    /// mesh's components. Whichever of the two is missing, the other still makes a list.
    static func list(_ components: [AssemblyComponent]?, mesh: PartMesh?) -> [AssemblyPart] {
        let placed = mesh?.components ?? []
        let byName = Dictionary(grouping: placed.indices, by: { placed[$0].name })
        var out: [AssemblyPart] = []
        for c in components ?? [] {
            let name = c.name ?? "Part"
            let copies = byName[name] ?? []
            out.append(AssemblyPart(id: out.count, name: name, quantity: c.quantity ?? max(copies.count, 1),
                                    color: PartColor(c.color) ?? copies.first.flatMap { placed[$0].color },
                                    material: c.material.flatMap { $0.isEmpty ? nil : $0 }, copies: copies))
        }
        // Components the list doesn't name — all of them, when there is no list.
        let listed = Set(out.map(\.name))
        for (name, copies) in byName.filter({ !listed.contains($0.key) }).sorted(by: { $0.value[0] < $1.value[0] }) {
            out.append(AssemblyPart(id: out.count, name: name, quantity: copies.count,
                                    color: placed[copies[0]].color, copies: copies))
        }
        return out
    }
}
