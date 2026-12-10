import SwiftUI

/// An assembly's parts, in the sidebar card: choose one to light up its copies in the view,
/// hide it, or look at it by itself.
struct PartsList: View {
    var parts: [AssemblyPart]
    @Environment(AppModel.self) private var model
    @State private var showAll = false

    /// Longer lists than this open on request.
    private static let short = 12

    var body: some View {
        let long = parts.count > Self.short + 3
        VStack(alignment: .leading, spacing: 2) {
            HStack {
                SectionLabel(text: "Parts List")
                Spacer()
                if !model.hiddenParts.isEmpty {
                    Button("Show all") { model.showAllParts() }
                        .buttonStyle(PlainTextButtonStyle())
                        .typo(10, .medium)
                        .accessibilityLabel("Show all parts")
                }
            }
            .padding(.bottom, 6)
            ForEach(long && !showAll ? Array(parts.prefix(Self.short)) : parts) { PartRow(part: $0, alone: parts.count == 1) }
            if long {
                Button(showAll ? "Show fewer" : "Show all \(parts.count) parts") { showAll.toggle() }
                    .buttonStyle(PlainTextButtonStyle())
                    .typo(10, .medium)
                    .padding(.top, 4)
            }
        }
    }
}

private struct PartRow: View {
    var part: AssemblyPart
    /// The only part there is: nothing to hide it from.
    var alone: Bool
    @Environment(AppModel.self) private var model
    @Environment(\.palette) private var p

    var body: some View {
        let hidden = model.hiddenParts.contains(part.id), selected = model.selectedPart?.id == part.id
        HStack(spacing: 0) {
            Button {
                model.select(part)
                model.showPartSheet = false        // on an iPhone the list is over the view
            } label: {
                HStack(spacing: 7) {
                    PartSwatch(color: part.color)
                    VStack(alignment: .leading, spacing: 1) {
                        Text(part.name).typo(11, .medium).foregroundStyle(selected ? p.text : p.textMuted)
                            .lineLimit(2)
                        if let material = part.material {
                            Text(material).typo(9.5, .medium).foregroundStyle(p.textDim).lineLimit(1)
                        }
                    }
                    Spacer(minLength: 4)
                    if part.quantity != 1 {
                        Text("×\(part.quantity)").typo(10, .semibold, mono: true).foregroundStyle(p.text)
                    }
                }
                .opacity(hidden ? 0.45 : 1)
                .padding(.leading, 8).padding(.vertical, 5)
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .disabled(part.copies.isEmpty)
            .accessibilityLabel(part.spoken + (hidden ? ", hidden" : ""))
            .accessibilityHint("Highlights it in the 3D view")
            .accessibilityAddTraits(selected ? .isSelected : [])
            if !alone {
                Button { model.setHidden(part, !hidden) } label: {
                    Image(systemName: hidden ? "eye.slash" : "eye")
                        .font(.system(size: 10, weight: .medium))
                        .foregroundStyle(hidden ? p.text : p.textDim)
                        .frame(width: 26).frame(maxHeight: .infinity)
                        .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .disabled(part.copies.isEmpty)
                .help(hidden ? "Show \(part.name)" : "Hide \(part.name)")
                .accessibilityLabel(hidden ? "Show \(part.name)" : "Hide \(part.name)")
            }
        }
        .fixedSize(horizontal: false, vertical: true)
        .background(selected ? p.accentSoft : p.bg, in: RoundedRectangle(cornerRadius: 5, style: .continuous))
        .overlay { if selected { RoundedRectangle(cornerRadius: 5, style: .continuous).stroke(p.accent, lineWidth: 1) } }
        .contextMenu { if !alone, !part.copies.isEmpty { PartActions(part: part) } }
        .help(part.spoken)
    }
}

/// A part's colour as the view shows it.
struct PartSwatch: View {
    var color: PartColor?
    @Environment(\.palette) private var p

    var body: some View {
        RoundedRectangle(cornerRadius: 3, style: .continuous)
            .fill(color.map { Color(hex: $0.shown(dark: p.isDark)) } ?? ViewerStyle.plain(dark: p.isDark))
            .overlay(RoundedRectangle(cornerRadius: 3, style: .continuous).stroke(p.text.opacity(0.18), lineWidth: 1))
            .frame(width: 11, height: 11)
            .accessibilityHidden(true)
    }
}

/// What can be done with a part: in its row's menu, and on the card for what was clicked.
private struct PartActions: View {
    var part: AssemblyPart
    @Environment(AppModel.self) private var model

    var body: some View {
        let hidden = model.hiddenParts.contains(part.id)
        Button("Show Only This") { model.isolate(part); model.showPartSheet = false }
        Button(hidden ? "Show" : "Hide") { model.setHidden(part, !hidden) }
        if !model.hiddenParts.isEmpty {
            Button("Show All Parts") { model.showAllParts() }
        }
    }
}

struct PartMenu: View {
    var part: AssemblyPart
    @Environment(\.palette) private var p

    var body: some View {
        Menu { PartActions(part: part) } label: {
            Image(systemName: "ellipsis").font(.system(size: 11, weight: .semibold)).foregroundStyle(p.textMuted)
                .frame(width: 24, height: 22).contentShape(Rectangle())
        }
        .menuStyle(.button)
        .buttonStyle(.plain)
        .menuIndicator(.hidden)
        .fixedSize()
        .help("Hide this part, or show only it")
        .accessibilityLabel("More for \(part.name)")
    }
}

/// The part chosen in the list, shown over the view it is lit up in.
struct PartCard: View {
    var part: AssemblyPart
    var ask: () -> Void
    var close: () -> Void
    @Environment(\.palette) private var p

    var body: some View {
        HStack(alignment: .center, spacing: 14) {
            VStack(alignment: .leading, spacing: 3) {
                HStack(spacing: 6) {
                    PartSwatch(color: part.color)
                    Text(part.name).typo(12, .semibold).foregroundStyle(p.text)
                }
                Text([part.quantity == 1 ? "1 in the assembly" : "\(part.quantity) in the assembly", part.material]
                    .compactMap { $0 }.joined(separator: " · "))
                    .typo(10.5, .medium).foregroundStyle(p.textMuted)
            }
            .textSelection(.enabled)
            HStack(spacing: 6) {
                Button("Ask about this", action: ask).buttonStyle(PrimaryButtonStyle(compact: true))
                PartMenu(part: part)
                CardClose(help: "Clear selection", action: close)
            }
        }
        .viewerCard(p)
    }
}

/// Says the view isn't showing everything, and puts it back.
struct HiddenPartsNote: View {
    @Environment(AppModel.self) private var model
    @Environment(\.palette) private var p

    var body: some View {
        let n = model.hiddenParts.count
        HStack(spacing: 8) {
            Image(systemName: "eye.slash").font(.system(size: 10, weight: .medium)).foregroundStyle(p.textMuted)
            Text(n == 1 ? "1 part hidden" : "\(n) parts hidden").foregroundStyle(p.textMuted)
            Button("Show all") { model.showAllParts() }
                .buttonStyle(PlainTextButtonStyle())
                .foregroundStyle(p.isDark ? p.accent : p.text)
                .accessibilityLabel("Show all parts")
        }
        .typo(10.5, .medium)
        .padding(.horizontal, 7).frame(height: 24)
        .viewerBar(p)
    }
}

/// Pulls the assembly apart: 0 together, 1 with every part clear of the next.
struct ExplodeSlider: View {
    @Binding var amount: Double
    @Environment(\.palette) private var p

    var body: some View {
        HStack(spacing: 7) {
            Button { amount = amount > 0 ? 0 : 1 } label: {
                Label("Explode", systemImage: "square.3.layers.3d.middle.filled").labelStyle(.titleAndIcon)
                    .typo(10.5, .medium).fixedSize()
                    .foregroundStyle(amount > 0 ? p.text : p.textMuted)
                    .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .help(amount > 0 ? "Put the assembly back together" : "Pull the assembly apart")
            .accessibilityLabel(amount > 0 ? "Put back together" : "Pull apart")
            Slider(value: $amount, in: 0 ... 1)
                .controlSize(.mini)
                .frame(width: 96)
                .help("How far apart the parts are")
                .accessibilityLabel("Explode")
                .accessibilityValue("\(Int((amount * 100).rounded())) percent")
        }
        .padding(.horizontal, 8).frame(height: 24)
        .viewerBar(p)
    }
}

/// The sheets of a set of drawings, in the sidebar card.
struct SheetList: View {
    var sheets: [DrawingSheet]
    @Environment(AppModel.self) private var model
    @Environment(\.palette) private var p

    var body: some View {
        VStack(alignment: .leading, spacing: 2) {
            SectionLabel(text: "Sheets").padding(.bottom, 6)
            ForEach(sheets.indices, id: \.self) { i in
                let sheet = sheets[i], open = i == model.sheetIndex
                Button {
                    model.showSheet(i)
                    model.showPartSheet = false
                } label: {
                    HStack(alignment: .firstTextBaseline, spacing: 8) {
                        Text(sheet.number ?? "\(i + 1)").typo(10, .semibold, mono: true).foregroundStyle(p.text)
                        VStack(alignment: .leading, spacing: 1) {
                            Text(sheet.title ?? "").typo(10.5, .medium).foregroundStyle(open ? p.text : p.textMuted)
                                .lineLimit(2).multilineTextAlignment(.leading)
                            if let paper = sheet.paper {
                                Text(paper).typo(9.5, .medium).foregroundStyle(p.textDim)
                            }
                        }
                        Spacer(minLength: 0)
                    }
                    .padding(.horizontal, 8).padding(.vertical, 5)
                    .background(open ? p.accentSoft : p.bg, in: RoundedRectangle(cornerRadius: 5, style: .continuous))
                    .overlay { if open { RoundedRectangle(cornerRadius: 5, style: .continuous).stroke(p.accent, lineWidth: 1) } }
                    .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .accessibilityLabel("Sheet \(sheet.label)")
                .accessibilityAddTraits(open ? .isSelected : [])
            }
        }
    }
}
