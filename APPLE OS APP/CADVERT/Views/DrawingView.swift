import SwiftUI
#if os(macOS)
import AppKit
#else
import UIKit
#endif

/// The 2D view of a drawing session's drawing: pan, zoom, fit, and its Export menu.
struct DrawingPanel: View {
    @Environment(AppModel.self) private var model
    @Environment(\.palette) private var p
    @State private var fitRequest = 0

    var body: some View {
        @Bindable var model = model
        ZStack {
            DrawingCanvas(drawing: model.drawing, dark: p.isDark, foreground: p.text, fitRequest: fitRequest,
                          turnPage: { model.showSheet(model.sheetIndex + $0) })
                .opacity(model.currentSheet != nil && model.meshState != .ready ? 0.3 : 1)     // the sheet before, until this one comes
                .accessibilityElement()
                .accessibilityLabel(model.currentSheet.map { "Sheet \($0.label)" } ?? "Drawing")
            switch model.meshState {
            case .loading:
                VStack(spacing: 10) {
                    SpinnerRing(size: 22)
                    Text("Drawing…").typo(11, .medium).foregroundStyle(p.textMuted)
                }
            case .failed(let message):
                VStack(spacing: 8) {
                    Text("Couldn't show the drawing").typo(12, .semibold).foregroundStyle(p.text)
                    Text(message).typo(10.5, .medium).foregroundStyle(p.textMuted)
                        .multilineTextAlignment(.center).frame(maxWidth: 320)
                    Button("Try Again") { model.loadDrawing() }.buttonStyle(GhostButtonStyle())
                }
            case .ready, .none:
                EmptyView()
            }
            // A set's other sheets stay in reach while one loads, or if one won't.
            if model.meshState == .ready || (model.meshState != .none && model.currentSheet != nil) { overlays }
        }
        .background(p.bg)
        .clipped()
        .fileExporter(isPresented: $model.showFileExporter, document: model.fileExport,
                      contentType: model.fileExport?.contentType ?? .data,
                      defaultFilename: model.fileExport?.name) { result in
            if case .failure(let error) = result { model.showToast(error.localizedDescription) }
            else { model.showToast(model.fileExport?.saved ?? "Saved", success: true) }
        }
    }

    private var overlays: some View {
        VStack(spacing: 0) {
            HStack(alignment: .top) {
                DrawingTools { fitRequest += 1 }
                Spacer(minLength: 8)
                if let session = model.session, session.isSet {
                    SheetSwitcher(sheets: session.sheets, index: model.sheetIndex, show: model.showSheet)
                }
            }
            Spacer()
            HStack(alignment: .bottom) {
                ViewThatFits(in: .horizontal) {     // the sheet's name comes first where there isn't room for both
                    Text(hint).typo(10, .medium).foregroundStyle(p.textDim).lineLimit(1)
                    Color.clear.frame(width: 0, height: 0)
                }
                Spacer()
                if let drawing = model.drawing, model.meshState == .ready { legend(drawing) }
            }
        }
        .padding(10)
    }

    private func legend(_ drawing: DrawingPreview) -> some View {
        let s = model.session?.summary
        return VStack(alignment: .trailing, spacing: 2) {
            if let sheet = model.currentSheet {
                if let title = sheet.title, !title.isEmpty { Text(title).lineLimit(1) }
                Text(sheet.paper ?? drawing.sizeLabel).foregroundStyle(p.textMuted)
            } else if let sheet = s?.sheet, let scale = s?.scale {
                Text("\(sheet.replacingOccurrences(of: "_", with: " ")) at \(scale)")
            } else {
                Text(drawing.sizeLabel)
            }
        }
        .typo(10.5, .medium).foregroundStyle(p.text)
        .padding(.horizontal, 10).padding(.vertical, 6)
        .background(p.surface.opacity(0.92), in: RoundedRectangle(cornerRadius: 8, style: .continuous))
        .overlay(RoundedRectangle(cornerRadius: 8, style: .continuous).stroke(p.border, lineWidth: 1))
        .textSelection(.enabled)
    }

    private var hint: String {
        #if os(macOS)
        return "Drag to pan · Scroll to zoom · Double-click to fit"
        #else
        return "Drag to pan · Pinch to zoom · Double-tap to fit"
        #endif
    }
}

/// Which sheet of a set is open: the one before, a menu of them all, and the one after.
struct SheetSwitcher: View {
    var sheets: [DrawingSheet]
    var index: Int
    var show: (Int) -> Void
    @Environment(\.palette) private var p

    var body: some View {
        HStack(spacing: 0) {
            step(-1, "chevron.left", "Previous sheet")
            Menu {
                Picker("Sheet", selection: Binding(get: { index }, set: { show($0) })) {
                    ForEach(sheets.indices, id: \.self) { i in
                        Text(sheets[i].label.isEmpty ? "Sheet \(i + 1)" : sheets[i].label).tag(i)
                    }
                }
                .pickerStyle(.inline)
                .labelsHidden()
            } label: {
                HStack(spacing: 6) {
                    Text(sheet.number ?? "Sheet").typo(10.5, .semibold).foregroundStyle(p.text)
                    Text("\(index + 1) of \(sheets.count)").typo(10.5, .medium).foregroundStyle(p.textMuted)
                        .monospacedDigit()
                    Image(systemName: "chevron.down").font(.system(size: 7, weight: .bold)).foregroundStyle(p.textMuted)
                }
                .padding(.horizontal, 4).frame(height: 22)
                .contentShape(Rectangle())
            }
            .menuStyle(.button)
            .buttonStyle(.plain)
            .menuIndicator(.hidden)
            .fixedSize()
            .help("Choose a sheet")
            .accessibilityLabel("Sheet \(sheet.label), \(index + 1) of \(sheets.count)")
            .accessibilityHint("Choose another sheet")
            step(1, "chevron.right", "Next sheet")
        }
        .viewerBar(p)
    }

    private var sheet: DrawingSheet { sheets.indices.contains(index) ? sheets[index] : DrawingSheet() }

    @ViewBuilder
    private func step(_ by: Int, _ symbol: String, _ name: String) -> some View {
        let there = sheets.indices.contains(index + by)
        Button { show(index + by) } label: {
            Image(systemName: symbol).font(.system(size: 10, weight: .semibold)).foregroundStyle(p.textMuted)
                .frame(width: 26, height: 22).contentShape(Rectangle())
                .opacity(there ? 1 : 0.35)
        }
        .buttonStyle(.plain)
        .disabled(!there)
        .help(name)
        .accessibilityLabel(name)
        #if os(iOS)
        // On the Mac these belong to the View menu's items.
        .keyboardShortcut(by < 0 ? "[" : "]", modifiers: .command)
        #endif
    }
}

/// Fit, and the formats the drawing saves as.
private struct DrawingTools: View {
    var fit: () -> Void
    @Environment(AppModel.self) private var model
    @Environment(\.palette) private var p

    var body: some View {
        HStack(spacing: 0) {
            Button(action: fit) {
                Label("Fit", systemImage: "arrow.up.left.and.arrow.down.right")
                    .labelStyle(.titleAndIcon)
                    .typo(10.5, .medium).foregroundStyle(p.textMuted)
                    .padding(.horizontal, 8).frame(height: 22)
                    .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .help("Show the whole drawing")

            Menu {
                PartExportItems(model: model)
            } label: {
                if let kind = model.exporting {
                    HStack(spacing: 5) {
                        SpinnerRing(size: 10)
                        Text("Exporting \(kind.shortName)…")
                    }
                    .typo(10.5, .medium).foregroundStyle(p.textMuted)
                } else {
                    Label("Export", systemImage: "square.and.arrow.up").labelStyle(.titleAndIcon)
                        .typo(10.5, .medium).foregroundStyle(p.textMuted)
                }
            }
            .menuStyle(.button)
            .buttonStyle(.plain)
            .menuIndicator(.hidden)
            .fixedSize()
            .padding(.horizontal, 8).frame(height: 22)
            .disabled(model.exporting != nil)
            .help(help)
        }
        .viewerBar(p)
    }

    private var help: String {
        model.session?.isSet == true
            ? "Save all the sheets as one PDF or as DXF files, or this sheet by itself"
            : "Save the drawing as a DXF for AutoCAD and other CAD programs, or to print"
    }
}

// MARK: - Camera and drawing

/// Where the view looks: the drawing point at its centre, and how many points a drawing unit is.
struct DrawingCamera: Equatable {
    var center = CGPoint.zero
    var scale: CGFloat = 1

    mutating func fit(_ rect: CGRect, in size: CGSize) {
        guard size.width > 1, size.height > 1, rect.width > 0, rect.height > 0 else { return }
        center = CGPoint(x: rect.midX, y: rect.midY)
        scale = min(size.width / rect.width, size.height / rect.height) * 0.9
    }

    /// Drawing units → view points. `flipped`: the view's Y runs downward (UIKit).
    func transform(size: CGSize, flipped: Bool) -> CGAffineTransform {
        let sy = flipped ? -scale : scale
        return CGAffineTransform(a: scale, b: 0, c: 0, d: sy,
                                 tx: size.width / 2 - center.x * scale,
                                 ty: size.height / 2 - center.y * sy)
    }

    /// Zoom by `factor`, keeping the drawing point under `viewPoint` where it is.
    mutating func zoom(by factor: CGFloat, at viewPoint: CGPoint, size: CGSize, flipped: Bool, limits: ClosedRange<CGFloat>) {
        guard factor.isFinite, factor > 0 else { return }
        let before = viewPoint.applying(transform(size: size, flipped: flipped).inverted())
        scale = min(max(scale * factor, limits.lowerBound), limits.upperBound)
        let after = viewPoint.applying(transform(size: size, flipped: flipped).inverted())
        center.x += before.x - after.x
        center.y += before.y - after.y
    }

    /// Move the drawing by a distance in view points.
    mutating func pan(by delta: CGSize, flipped: Bool) {
        center.x -= delta.width / scale
        center.y -= (flipped ? -delta.height : delta.height) / scale
    }
}

enum DrawingRenderer {
    static func draw(_ d: DrawingPreview, in ctx: CGContext, size: CGSize, camera: DrawingCamera,
                     flipped: Bool, dark: Bool, foreground: CGColor) {
        let t = camera.transform(size: size, flipped: flipped)
        var dark = dark, foreground = foreground
        if let sheet = d.sheet {
            (dark, foreground) = (false, CGColor(gray: 0.07, alpha: 1))
            ctx.saveGState()
            ctx.setShadow(offset: CGSize(width: 0, height: flipped ? 3 : -3), blur: 14, color: CGColor(gray: 0, alpha: 0.3))
            ctx.setFillColor(CGColor(gray: 1, alpha: 1))
            ctx.fill(sheet.applying(t))
            ctx.restoreGState()
        }
        ctx.setLineCap(.round)
        ctx.setLineJoin(.round)
        // Each path is added under the drawing's transform and drawn under the view's, so lines
        // keep the same width in points however far the view is zoomed. On a sheet they are drawn
        // to scale instead, as they print.
        for f in d.fills {
            ctx.saveGState(); ctx.concatenate(t); ctx.addPath(f.path); ctx.restoreGState()
            ctx.setFillColor(f.color.cgColor(dark: dark, foreground: foreground))
            ctx.fillPath(using: .evenOdd)
        }
        for s in d.strokes {
            ctx.saveGState(); ctx.concatenate(t); ctx.addPath(s.path); ctx.restoreGState()
            ctx.setStrokeColor(s.color.cgColor(dark: dark, foreground: foreground))
            ctx.setLineWidth(d.sheet == nil ? lineWidth(s.width) : max(s.width * d.millimetre * camera.scale, 0.5))
            ctx.strokePath()
        }
    }

    /// A pen width in millimetres as a width on screen: thin lines stay visible, heavy ones
    /// stand out without swamping the drawing.
    static func lineWidth(_ mm: Double) -> CGFloat { CGFloat(min(max(mm * 4, 0.8), 3)) }

    /// How far the view may zoom out or in, relative to fitting the drawing.
    static func limits(for d: DrawingPreview, in size: CGSize) -> ClosedRange<CGFloat> {
        var fit = DrawingCamera()
        fit.fit(d.bounds, in: size)
        let s = max(fit.scale, 1e-9)
        return (s / 20)...(s * 2000)
    }
}

/// Which drawing a view last fitted, so a new drawing (or a redraw) is shown whole.
private struct FitKey: Equatable {
    var session: String
    var version: Int
    var sheet: Int

    init(_ d: DrawingPreview) { (session, version, sheet) = (d.sessionId, d.version, d.index) }
}

struct DrawingCanvas {
    var drawing: DrawingPreview?
    var dark: Bool
    var foreground: Color
    var fitRequest: Int
    /// Go this many sheets on (the arrow and page keys, while the drawing has the keyboard).
    var turnPage: (Int) -> Void = { _ in }
}

#if os(macOS)
extension DrawingCanvas: NSViewRepresentable {
    func makeNSView(context: Context) -> DrawingNSView { DrawingNSView() }

    func updateNSView(_ view: DrawingNSView, context: Context) {
        view.turnPage = turnPage
        view.update(drawing: drawing, dark: dark, foreground: NSColor(foreground).cgColor, fitRequest: fitRequest)
    }
}

final class DrawingNSView: NSView {
    private var drawing: DrawingPreview?
    private var dark = false
    private var foreground = CGColor(gray: 0, alpha: 1)
    private var camera = DrawingCamera()
    private var fitted: FitKey?
    private var fitRequest = 0
    private var needsFit = true
    /// Set once the user pans or zooms; until then a resize keeps the drawing fitted.
    private var moved = false

    var turnPage: (Int) -> Void = { _ in }

    override var isFlipped: Bool { false }
    override var isOpaque: Bool { false }
    override var acceptsFirstResponder: Bool { true }

    func update(drawing: DrawingPreview?, dark: Bool, foreground: CGColor, fitRequest: Int) {
        let key = drawing.map(FitKey.init)
        if key != fitted || fitRequest != self.fitRequest { needsFit = true }
        self.drawing = drawing
        self.dark = dark
        self.foreground = foreground
        self.fitRequest = fitRequest
        needsDisplay = true
    }

    override func setFrameSize(_ newSize: NSSize) {
        super.setFrameSize(newSize)
        if !moved { needsFit = true }
    }

    override func draw(_ dirtyRect: NSRect) {
        guard let d = drawing, let ctx = NSGraphicsContext.current?.cgContext else { return }
        if needsFit, bounds.width > 1, bounds.height > 1 {
            camera.fit(d.bounds, in: bounds.size)
            fitted = FitKey(d)
            needsFit = false
            moved = false
        }
        DrawingRenderer.draw(d, in: ctx, size: bounds.size, camera: camera, flipped: false,
                             dark: dark, foreground: foreground)
    }

    private func zoom(by factor: CGFloat, at event: NSEvent) {
        guard let d = drawing else { return }
        let p = convert(event.locationInWindow, from: nil)
        camera.zoom(by: factor, at: p, size: bounds.size, flipped: false,
                    limits: DrawingRenderer.limits(for: d, in: bounds.size))
        moved = true
        needsDisplay = true
    }

    override func scrollWheel(with event: NSEvent) {
        let dy = event.hasPreciseScrollingDeltas ? event.scrollingDeltaY : event.scrollingDeltaY * 10
        zoom(by: pow(1.006, dy), at: event)
    }

    override func magnify(with event: NSEvent) {
        zoom(by: 1 + event.magnification, at: event)
    }

    override func keyDown(with event: NSEvent) {
        switch event.specialKey {
        case .leftArrow, .upArrow, .pageUp: turnPage(-1)
        case .rightArrow, .downArrow, .pageDown: turnPage(1)
        default: super.keyDown(with: event)
        }
    }

    override func mouseDown(with event: NSEvent) {
        if event.clickCount == 2 {
            needsFit = true
            needsDisplay = true
        }
    }

    override func mouseDragged(with event: NSEvent) {
        camera.pan(by: CGSize(width: event.deltaX, height: -event.deltaY), flipped: false)
        moved = true
        needsDisplay = true
    }

    override func resetCursorRects() {
        addCursorRect(bounds, cursor: .openHand)
    }
}
#else
extension DrawingCanvas: UIViewRepresentable {
    func makeUIView(context: Context) -> DrawingUIView { DrawingUIView() }

    func updateUIView(_ view: DrawingUIView, context: Context) {
        view.update(drawing: drawing, dark: dark, foreground: UIColor(foreground).cgColor, fitRequest: fitRequest)
    }
}

final class DrawingUIView: UIView {
    private var drawing: DrawingPreview?
    private var dark = false
    private var foreground = CGColor(gray: 0, alpha: 1)
    private var camera = DrawingCamera()
    private var fitted: FitKey?
    private var fitRequest = 0
    private var needsFit = true
    private var moved = false

    override init(frame: CGRect) {
        super.init(frame: frame)
        isOpaque = false
        backgroundColor = .clear
        contentMode = .redraw
        addGestureRecognizer(UIPanGestureRecognizer(target: self, action: #selector(pan(_:))))
        addGestureRecognizer(UIPinchGestureRecognizer(target: self, action: #selector(pinch(_:))))
        let twice = UITapGestureRecognizer(target: self, action: #selector(fitAgain))
        twice.numberOfTapsRequired = 2
        addGestureRecognizer(twice)
    }

    required init?(coder: NSCoder) { fatalError("init(coder:) is not used") }

    func update(drawing: DrawingPreview?, dark: Bool, foreground: CGColor, fitRequest: Int) {
        let key = drawing.map(FitKey.init)
        if key != fitted || fitRequest != self.fitRequest { needsFit = true }
        self.drawing = drawing
        self.dark = dark
        self.foreground = foreground
        self.fitRequest = fitRequest
        setNeedsDisplay()
    }

    override func layoutSubviews() {
        super.layoutSubviews()
        if !moved { needsFit = true }
        setNeedsDisplay()
    }

    override func draw(_ rect: CGRect) {
        guard let d = drawing, let ctx = UIGraphicsGetCurrentContext() else { return }
        if needsFit, bounds.width > 1, bounds.height > 1 {
            camera.fit(d.bounds, in: bounds.size)
            fitted = FitKey(d)
            needsFit = false
            moved = false
        }
        DrawingRenderer.draw(d, in: ctx, size: bounds.size, camera: camera, flipped: true,
                             dark: dark, foreground: foreground)
    }

    @objc private func pan(_ g: UIPanGestureRecognizer) {
        let t = g.translation(in: self)
        camera.pan(by: CGSize(width: t.x, height: t.y), flipped: true)
        g.setTranslation(.zero, in: self)
        moved = true
        setNeedsDisplay()
    }

    @objc private func pinch(_ g: UIPinchGestureRecognizer) {
        guard let d = drawing else { return }
        camera.zoom(by: g.scale, at: g.location(in: self), size: bounds.size, flipped: true,
                    limits: DrawingRenderer.limits(for: d, in: bounds.size))
        g.scale = 1
        moved = true
        setNeedsDisplay()
    }

    @objc private func fitAgain() {
        needsFit = true
        setNeedsDisplay()
    }
}
#endif
