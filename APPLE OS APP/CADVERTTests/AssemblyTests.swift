import SceneKit
import XCTest
import simd
@testable import CADVERT

/// Assemblies: what the mesh says of its components, the parts list, pulling it apart, and
/// what the 3D view then shows and picks.
final class AssemblyTests: XCTestCase {
    struct Box {
        var name: String
        var color: String? = "#808080"
        var lo: SIMD3<Float>
        var hi: SIMD3<Float>
    }

    /// A lid on a box — the faces they touch at coincide.
    private let lidded = [
        Box(name: "Box", color: "#ff0000", lo: SIMD3(0, 0, 0), hi: SIMD3(40, 40, 20)),
        Box(name: "Lid", color: "#0000ff", lo: SIMD3(0, 0, 20), hi: SIMD3(40, 40, 24)),
    ]

    /// Boxes packed as the engine packs a mesh: six faces and twelve edges each.
    private func packed(_ boxes: [Box], components: String? = nil) -> Data {
        var positions: [Float] = [], normals: [Float] = [], triangles: [UInt32] = [], faces: [UInt32] = []
        var points: [Float] = [], segments: [UInt32] = []
        for b in boxes {
            func corner(_ i: Int) -> SIMD3<Float> {
                SIMD3(i & 1 == 0 ? b.lo.x : b.hi.x, i & 2 == 0 ? b.lo.y : b.hi.y, i & 4 == 0 ? b.lo.z : b.hi.z)
            }
            let sides: [([Int], SIMD3<Float>)] = [
                ([0, 4, 6, 2], SIMD3(-1, 0, 0)), ([1, 3, 7, 5], SIMD3(1, 0, 0)), ([0, 1, 5, 4], SIMD3(0, -1, 0)),
                ([2, 6, 7, 3], SIMD3(0, 1, 0)), ([0, 2, 3, 1], SIMD3(0, 0, -1)), ([4, 5, 7, 6], SIMD3(0, 0, 1)),
            ]
            for (corners, normal) in sides {
                let v = UInt32(positions.count / 3)
                faces += [UInt32(triangles.count / 3), 2]
                for i in corners {
                    let p = corner(i)
                    positions += [p.x, p.y, p.z]; normals += [normal.x, normal.y, normal.z]
                }
                triangles += [v, v + 1, v + 2, v, v + 2, v + 3]
            }
            for (i, j) in [(0, 1), (1, 3), (3, 2), (2, 0), (4, 5), (5, 7), (7, 6), (6, 4), (0, 4), (1, 5), (2, 6), (3, 7)] {
                let (p, q) = (corner(i), corner(j))
                segments += [UInt32(points.count / 3), UInt32(points.count / 3 + 1)]
                points += [p.x, p.y, p.z, q.x, q.y, q.z]
            }
        }
        let lo = boxes.map(\.lo).reduce(boxes[0].lo, simd_min), hi = boxes.map(\.hi).reduce(boxes[0].hi, simd_max)
        let listed = components ?? boxes.enumerated().map { i, b in
            #"{"name": "\#(b.name)", "color": \#(b.color.map { "\"\($0)\"" } ?? "null"), "first": \#(i * 6), "count": 6}"#
        }.joined(separator: ", ")
        var head = Data("""
        {"units": "mm", "vertices": \(positions.count / 3), "triangles": \(triangles.count / 3), "faces": \(faces.count / 2), \
        "edge_points": \(points.count / 3), "edge_segments": \(segments.count / 2), \
        "bbox": [\(lo.x), \(lo.y), \(lo.z), \(hi.x), \(hi.y), \(hi.z)], "components": [\(listed)]}
        """.utf8)
        while head.count % 4 != 0 { head.append(0x20) }
        var d = Data("CVM1".utf8)
        withUnsafeBytes(of: UInt32(head.count).littleEndian) { d.append(contentsOf: $0) }
        d.append(head)
        func add<T>(_ values: [T]) { values.withUnsafeBytes { d.append(contentsOf: $0) } }
        add(positions); add(normals); add(triangles); add(faces); add(points); add(segments)
        return d
    }

    private func mesh(_ boxes: [Box], components: String? = nil) throws -> PartMesh {
        try PartMesh(data: packed(boxes, components: components), sessionId: "s1")
    }

    // MARK: The mesh

    func testReadsTheComponents() throws {
        let m = try mesh(lidded)
        XCTAssertEqual(m.components.map(\.name), ["Box", "Lid"])
        XCTAssertEqual(m.components.map(\.color), [PartColor(hex: 0xFF0000), PartColor(hex: 0x0000FF)])
        XCTAssertEqual(m.components[1].faces, 6 ..< 12)
        XCTAssertEqual(m.components[1].triangles, 12 ..< 24)
        XCTAssertEqual(m.components[1].boundsMin, SIMD3(0, 0, 20))
        XCTAssertEqual(m.component(ofFace: 6), 0)            // face IDs count from 1
        XCTAssertEqual(m.component(ofFace: 7), 1)
        XCTAssertNil(m.component(ofFace: 13))
    }

    /// Faces no component claims — a file may hold some — belong to none, and still draw.
    func testFacesLeftOver() throws {
        let m = try mesh(lidded, components: #"{"name": "Lid", "first": 6, "count": 6}"#)
        XCTAssertNil(m.component(ofFace: 1))
        XCTAssertEqual(m.component(ofFace: 12), 0)
        XCTAssertNil(m.components[0].color)
    }

    func testAComponentListThatDoesNotFitIsIgnored() throws {
        for bad in [#"{"first": 0, "count": 13}"#, #"{"first": -1, "count": 2}"#, #"{"first": 0, "count": -1}"#,
                    #"{"first": 0, "count": 6}, {"first": 5, "count": 7}"#] {
            let m = try mesh(lidded, components: bad)
            XCTAssertTrue(m.components.isEmpty, bad)
            XCTAssertEqual(m.triangleCount, 24)              // the part still shows, in one piece
        }
        XCTAssertTrue(try mesh(lidded, components: "").components.isEmpty)
    }

    /// Where the lid sits on the box each has an edge in the same place: one goes with each.
    func testEdgesGoWithTheirOwnPart() throws {
        let m = try mesh(lidded)
        XCTAssertEqual(m.edgeOwners, Array(repeating: 0, count: 12) + Array(repeating: 1, count: 12))
        // Copies in a row, each touching the next.
        let row = try mesh((0 ..< 5).map { Box(name: "Brick", lo: SIMD3(Float($0) * 10, 0, 0), hi: SIMD3(Float($0 + 1) * 10, 5, 5)) })
        XCTAssertEqual(row.edgeOwners, (0 ..< 5).flatMap { Array(repeating: Int32($0), count: 12) })
        XCTAssertTrue(try mesh([lidded[0]]).edgeOwners.isEmpty)
    }

    func testPullingApart() throws {
        let m = try mesh(lidded)
        let gap = { (by: Float) in (m.components[1].boundsMin.z + m.apart[1].z * by) - (m.components[0].boundsMax.z + m.apart[0].z * by) }
        XCTAssertEqual(gap(0), 0)
        XCTAssertGreaterThan(gap(1), 2)                      // the lid comes off upward
        XCTAssertEqual(m.apart[1].x, 0, accuracy: 1e-4)

        // A shaft through a block comes out along its length, clear of it.
        let shaft = try mesh([Box(name: "Block", lo: SIMD3(0, 0, 0), hi: SIMD3(30, 30, 30)),
                              Box(name: "Shaft", lo: SIMD3(10, -20, 10), hi: SIMD3(20, 50, 20))])
        let moved = shaft.apart[1] - shaft.apart[0]
        XCTAssertGreaterThan(abs(moved.y), 50)
        XCTAssertEqual(moved.x, 0, accuracy: 1e-3)
    }

    func testBoundsFollowWhatShows() throws {
        let m = try mesh(lidded)
        XCTAssertEqual(m.bounds().max, SIMD3(40, 40, 24))
        XCTAssertEqual(m.bounds(hiding: [1]).max, SIMD3(40, 40, 20))
        XCTAssertEqual(m.bounds(hiding: [0, 1]).max, SIMD3(40, 40, 24))     // nothing shows: the whole
        XCTAssertGreaterThan(m.bounds(exploded: 1).max.z, 26)
        // A face of the lid is where the lid has gone.
        let still = try XCTUnwrap(m.region(ofFaces: [12])).center, gone = try XCTUnwrap(m.region(ofFaces: [12], exploded: 1)).center
        XCTAssertEqual(gone.z - still.z, m.apart[1].z, accuracy: 1e-3)
    }

    // MARK: The parts list

    func testPartsListMatchesTheMesh() throws {
        let m = try mesh([lidded[0], Box(name: "Screw", lo: SIMD3(2, 2, 20), hi: SIMD3(4, 4, 24)),
                          Box(name: "Screw", lo: SIMD3(8, 2, 20), hi: SIMD3(10, 4, 24))])
        let listed = [AssemblyComponent(name: "Screw", quantity: 2, color: "#222222", material: "steel"),
                      AssemblyComponent(name: "Box", quantity: 1, color: nil, material: "")]
        let parts = AssemblyPart.list(listed, mesh: m)
        XCTAssertEqual(parts.map(\.name), ["Screw", "Box"])              // the engine's order
        XCTAssertEqual(parts[0].copies, [1, 2])
        XCTAssertEqual(parts[0].spoken, "Screw, 2 copies, steel")
        XCTAssertEqual(parts[1].color, PartColor(hex: 0xFF0000))         // from the mesh
        XCTAssertNil(parts[1].material)
        XCTAssertEqual(parts[1].spoken, "Box")
        // Either can be missing.
        XCTAssertEqual(AssemblyPart.list(nil, mesh: m).map(\.quantity), [1, 2])
        XCTAssertEqual(AssemblyPart.list(listed, mesh: nil).map(\.copies), [[], []])
        XCTAssertTrue(AssemblyPart.list(nil, mesh: nil).isEmpty)
    }

    func testPartColors() {
        XCTAssertEqual(PartColor("#8aa0b4")?.hex, 0x8AA0B4)
        for bad in ["8aa0b4", "#8aa", "#gggggg", "red", ""] { XCTAssertNil(PartColor(bad), bad) }
        XCTAssertNil(PartColor(nil))
        // Shown as given, except where it would be lost against the background.
        XCTAssertEqual(PartColor(hex: 0x8AA0B4).shown(dark: true), 0x8AA0B4)
        XCTAssertEqual(PartColor(hex: 0x8AA0B4).shown(dark: false), 0x8AA0B4)
        XCTAssertGreaterThan(PartColor(hex: 0x101010).shown(dark: true), 0x303030)
        XCTAssertEqual(PartColor(hex: 0x101010).shown(dark: false), 0x101010)
        XCTAssertLessThan(PartColor(hex: 0xFFFFFF).shown(dark: false), 0xE0E0E0)
        XCTAssertEqual(PartColor(hex: 0xFFFFFF).shown(dark: true), 0xFFFFFF)
    }

    // MARK: The session and the view

    private static func payload(version: Int = 1, extra: String = "") -> Data {
        Data("""
        {"session_id": "s1", "hsd": "h", "images": [], "format": "Generated", "is_mesh": false, "filename": "Box.step",
         "units": "mm", "design": true, "version": \(version), "summary": {"faces": 12, "edges": 24}\(extra)}
        """.utf8)
    }
    private static let listed = ##", "assembly": true, "components": [{"name": "Box", "quantity": 1, "color": "#ff0000", "material": "ABS"}, {"name": "Lid", "quantity": 1, "color": "#0000ff", "material": null}]"##

    func testPayloadDecodesWithAndWithoutTheNewFields() throws {
        let new = PartSession(try JSONDecoder().decode(ConvertResponse.self, from: Self.payload(extra: Self.listed)))
        XCTAssertTrue(new.isAssembly)
        XCTAssertEqual(new.partCount, 2)
        XCTAssertEqual(new.components.map(\.material), ["ABS", nil])
        XCTAssertEqual(new.systemSummaryLine, "Box.step processed · 2 parts · 12 faces · 24 edges · mm")
        XCTAssertTrue(PartExport.bom.isAvailable(for: new))
        let old = PartSession(try JSONDecoder().decode(ConvertResponse.self, from: Self.payload()))
        XCTAssertFalse(old.isAssembly)
        XCTAssertTrue(old.components.isEmpty)
        XCTAssertFalse(PartExport.bom.isAvailable(for: old))
    }

    @MainActor
    func testChoosingHidingAndIsolatingParts() async throws {
        let mesh = packed(lidded)
        let engine = try await FakeEngine { path in
            switch path {
            case "/config": return Data(#"{"design": true, "assemblies": true}"#.utf8)
            case "/mesh/s1": return mesh
            default: return nil
            }
        }
        let model = await AppModel.connected(to: engine)
        let first = try JSONDecoder().decode(ConvertResponse.self, from: Self.payload(extra: Self.listed))
        model.session = PartSession(first)
        model.applyBuiltPart(first, recipe: nil)
        XCTAssertEqual(model.parts.map(\.name), ["Box", "Lid"])         // listed before the mesh comes
        XCTAssertFalse(model.canExplode)
        await model.wait { model.meshState == .ready }
        XCTAssertTrue(model.canExplode)
        XCTAssertEqual(model.parts.map(\.copies), [[0], [1]])

        let lid = model.parts[1]
        model.select(lid)
        XCTAssertEqual(model.highlightedFaces, Array(7 ... 12))
        model.select(lid)                                               // again lets go
        XCTAssertNil(model.selectedPart)
        XCTAssertTrue(model.highlightedFaces.isEmpty)

        model.select(lid)
        model.setHidden(lid, true)
        XCTAssertNil(model.selectedPart)                                // what can't be seen isn't chosen
        XCTAssertEqual(model.hiddenComponents, [1])
        XCTAssertEqual(model.shownSize, SIMD3(40, 40, 20))
        model.isolate(lid)
        XCTAssertEqual(model.hiddenComponents, [0])
        model.show(ViewerHighlight(faces: [1], label: ""))              // an answer points to the box
        XCTAssertTrue(model.hiddenComponents.isEmpty)
        model.isolate(lid)
        model.showAllParts()
        XCTAssertTrue(model.hiddenParts.isEmpty)

        model.explode = 0.5
        XCTAssertEqual(model.shownSize, SIMD3(40, 40, 24))              // measured as assembled
        XCTAssertEqual(model.shownSizeNote, "As assembled")

        // Rebuilt: everything shows again.
        model.setHidden(lid, true)
        model.applyBuiltPart(try JSONDecoder().decode(ConvertResponse.self, from: Self.payload(version: 2, extra: Self.listed)), recipe: nil)
        XCTAssertTrue(model.hiddenParts.isEmpty)
    }

    /// Clicks land on what is drawn there: where parts have moved to, and never on a hidden one.
    @MainActor
    func testPickingWhenExplodedAndHidden() throws {
        let m = try mesh(lidded)
        let view = SCNView(frame: CGRect(x: 0, y: 0, width: 400, height: 400)), c = ViewerController()
        view.scene = c.scene
        view.pointOfView = c.cameraNode
        c.view = view
        c.setDark(true)
        c.show(m)
        c.apply(ViewCommand(preset: .front, animated: false))
        var picked: Int?
        c.onPick = { picked = $0 }
        /// What is picked at a point of the assembly, seen from the front.
        func pick(_ at: SIMD3<Float>) -> Int? {
            picked = nil
            let p = view.projectPoint(SCNVector3(at))
            c.pick(at: CGPoint(x: CGFloat(p.x), y: CGFloat(p.y)))
            return picked
        }
        let box = SIMD3<Float>(20, 0, 10), lid = SIMD3<Float>(20, 0, 22)
        XCTAssertEqual(pick(box), 3)                                    // each one's front face
        XCTAssertEqual(pick(lid), 9)

        c.arrange(hidden: [1], exploded: 0)
        XCTAssertNil(pick(lid))
        XCTAssertEqual(pick(box), 3)

        for step in 1 ... 20 { c.arrange(hidden: [], exploded: Float(step) / 20) }     // as the slider is dragged; a jump eases there
        XCTAssertEqual(pick(lid + m.apart[1]), 9)
        XCTAssertEqual(pick(box + m.apart[0]), 3)
        let between = (box + m.apart[0] + SIMD3(0, 0, 10) + lid + m.apart[1] - SIMD3(0, 0, 2)) / 2
        XCTAssertNil(pick(between))                                     // the gap they left
    }

    func testWordsForAssemblies() throws {
        let old = try JSONDecoder().decode(ServerConfig.self, from: Data(#"{"design": true, "drawing": true}"#.utf8))
        let new = try JSONDecoder().decode(ServerConfig.self, from: Data(#"{"design": true, "assemblies": true, "drawing_sets": true}"#.utf8))
        XCTAssertNil(old.assemblies)
        XCTAssertNil(old.drawingSets)
        XCTAssertEqual(new.assemblies, true)
        XCTAssertEqual(new.drawingSets, true)
        // An older engine isn't asked for what it can't make.
        XCTAssertTrue(DesignKind.part.introduction(old).hasPrefix("New part ·"))
        XCTAssertTrue(DesignKind.part.introduction(new).hasPrefix("New part or assembly ·"))
        XCTAssertFalse(SuggestedDesigns.for(old).contains { $0.contains("hinge") })
        for word in ["hinge", "thread", "mouse"] { XCTAssertTrue(SuggestedDesigns.for(new).contains { $0.contains(word) }, word) }
        XCTAssertEqual(ToolLabels.map["build_assembly"], "Building the assembly")
    }
}
