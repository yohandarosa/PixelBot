import SwiftUI

@main
struct PixelBot: App {
    @StateObject private var run = Run()

    var body: some Scene {
        Window("PixelBot", id: "pixelbot") {
            Dashboard(run: run)
                .preferredColorScheme(.dark)
                .onAppear {
                    run.installStopKey()
                }
                .onDisappear { run.stop() }
        }
        .defaultSize(width: 320, height: 796)
    }
}

private final class DashboardControls: ObservableObject {
    @Published var showDebug = false
    @Published var previewOnly = false
}

struct Dashboard: View {
    @ObservedObject var run: Run

    @StateObject private var controls = DashboardControls()

    private var live: Bool { run.mode != "demo" && !controls.previewOnly }

    private var layout: MirrorLayout {
        let size = run.image?.size ?? CGSize(width: 393, height: 852)
        let ratio = run.mode == "demo" ? 9.0 / 16.0 : size.height / max(size.width, 1)
        return MirrorLayout(heightRatio: ratio, debug: controls.showDebug)
    }

    var body: some View {
        GeometryReader { area in
            let width = min(area.size.width / layout.columns, area.size.height / layout.totalHeight)
            HStack(spacing: 0) {
                VStack(spacing: 0) {
                    header.frame(height: width * 0.16)
                    mirror.frame(width: width, height: width * layout.heightRatio)
                    footer.frame(height: width * 0.16)
                }
                .frame(width: width)
                if controls.showDebug {
                    diagnostics(width: width).frame(width: width)
                }
            }
            .frame(width: area.size.width, height: area.size.height)
        }
        .background(WindowSizing(layout: layout))
        .background(Color(white: 0.065))
        .task(id: run.mode) { await run.mirror() }
        .onChange(of: run.mode) {
            run.armed = false
            run.latest = nil
            run.trail = []
            run.displayedGrid = nil
            run.scoreGained = 0
            run.decisionCount = 0
            run.status = "Ready"
        }
    }

    private var header: some View {
        HStack(spacing: 10) {
            Image("Robot").resizable().frame(width: 30, height: 30)
                .clipShape(.rect(cornerRadius: 8)).accessibilityHidden(true)
            Picker("Game", selection: $run.mode) {
                Text("Simulation").tag("demo")
                Text("2048").tag("laya")
                Text("Block Blast").tag("blocks")
            }
            .labelsHidden().pickerStyle(.menu).frame(width: 110)
            .disabled(run.running)
            Spacer()
            Button {
                controls.showDebug.toggle()
            } label: {
                Label("Debug", systemImage: "sidebar.right")
                    .padding(.horizontal, 8).frame(height: 32)
                    .background(.white.opacity(controls.showDebug ? 0.18 : 0.07), in: Capsule())
            }
            .buttonStyle(.plain)
            .keyboardShortcut("d", modifiers: .command)
        }
        .padding(.horizontal, 10)
    }

    private var footer: some View {
        HStack(spacing: 6) {
            Circle().fill(run.running ? Color.green : .secondary).frame(width: 7, height: 7)
            Text(run.mode == "demo" ? "Demo" : live ? "Live input" : "Preview")
                .font(.callout.weight(.medium)).foregroundStyle(.secondary)
            Spacer()
            control("Start", icon: "play.fill", primary: true,
                    disabled: run.running || (run.mode != "demo" && run.image == nil)) {
                // Only an explicit Start in live mode authorizes device input.
                run.armed = live
                run.start()
            }
            .help(live ? "Start sending gestures to the iPhone" : "Run without sending gestures")
            control("Stop", icon: "stop.fill", primary: false, disabled: !run.running) {
                run.stop()
            }
        }
        .padding(.horizontal, 10)
    }

    private func control(_ title: String, icon: String, primary: Bool,
                         disabled: Bool, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            Label(title, systemImage: icon)
                .font(.body.weight(.semibold))
                .frame(width: 76, height: 34)
                .foregroundStyle(primary ? Color.black : .white)
                .background(primary ? Color.white : Color(white: 0.16), in: Capsule())
                .contentShape(Capsule())
        }
        .buttonStyle(.plain).disabled(disabled).opacity(disabled ? 0.42 : 1)
    }

    @ViewBuilder private var mirror: some View {
        if run.mode == "demo" {
            ZStack {
                Color(white: 0.1)
                CursorLayer(points: run.trail, step: run.latest)
            }
            .aspectRatio(16.0 / 9.0, contentMode: .fit)
        } else if let image = run.image {
            Image(nsImage: image).resizable().scaledToFit()
        } else {
            Text(run.streamStatus).foregroundStyle(.secondary)
        }
    }

    private func diagnostics(width: CGFloat) -> some View {
        let inset = max(10, width * 0.045)
        let side = width - 4 * inset
        let compact = width < 345
        let gap = min(18, max(6, (width - 228) / 8))
        return ScrollView {
            VStack(alignment: .leading, spacing: gap) {
                HStack {
                    Text("Debug").font(.title2.weight(.semibold))
                    Spacer()
                    Button { controls.showDebug = false } label: {
                        Image(systemName: "xmark").frame(width: 24, height: 24)
                            .foregroundStyle(.secondary)
                    }
                    .buttonStyle(.plain)
                    .accessibilityLabel("Close Debug")
                }
                if run.mode != "demo" {
                    VStack(spacing: compact ? 6 : 10) {
                        HStack {
                            Text("Model")
                            Spacer()
                            Picker("Model", selection: run.blocks ? $run.blockPolicy : $run.policy) {
                                ForEach(run.availablePolicies, id: \.self) { policy in
                                    Text(policy.title).tag(policy)
                                }
                            }
                            .labelsHidden().pickerStyle(.menu).fixedSize()
                            .help("Switch at the next decision. The first use loads the model.")
                        }
                        Divider()
                        HStack {
                            Text("Preview only")
                            Spacer()
                            Toggle("Preview only", isOn: $controls.previewOnly)
                                .labelsHidden().toggleStyle(.switch).disabled(run.running)
                        }
                    }
                    .inspectorGroup(inset, vertical: gap)
                }
                HStack(alignment: .firstTextBaseline, spacing: 7) {
                    Circle().fill(run.running ? Color.mint : Color.secondary)
                        .frame(width: 7, height: 7)
                    Text(run.status).font(.callout).textSelection(.enabled)
                        .fixedSize(horizontal: false, vertical: true)
                }
                .foregroundStyle(.secondary)
                .padding(.horizontal, 3)
                if run.mode != "demo" {
                    VStack(spacing: gap) {
                        HStack {
                            Text("Last decision")
                            Spacer()
                            if let key = run.latest?.model, let last = Run.Policy(rawValue: key) {
                                Text(last.title).foregroundStyle(.secondary)
                            }
                        }
                        .font(.callout)
                        if run.blocks {
                            PlacementPanel(step: run.latest, side: side)
                        } else {
                            LayaPanel(run: run, side: side)
                        }
                    }
                    .inspectorGroup(inset, vertical: gap)
                }
                Text("Performance").font(.callout).foregroundStyle(.secondary)
                    .padding(.leading, 3)
                VStack(spacing: gap) {
                    HStack(spacing: 4) {
                        metric("Steps", String(run.latest?.step ?? 0))
                        metric("Steps/s", String(format: "%.1f", run.rate))
                        metric("Inference", run.latest.map { String(format: "%.2f ms", $0.inferenceMS) } ?? "—")
                    }
                    Divider()
                    HStack(spacing: 4) {
                        metric("MJPEG FPS", run.streamFPS > 0 ? String(format: "%.1f", run.streamFPS) : "—")
                        metric("Frame gap", milliseconds(run.arrivalGapMS))
                        metric("Mac delay", milliseconds(run.deliveryMS))
                    }
                }
                .inspectorGroup(inset, vertical: gap)
            }
            .padding(inset)
            .frame(width: width)
        }
        .background(Color(white: 0.065))
        .overlay(alignment: .leading) { Divider() }
    }

    private func milliseconds(_ value: Double?) -> String {
        value.map { String(format: "%.1f ms", $0) } ?? "—"
    }

    private func metric(_ label: String, _ value: String) -> some View {
        VStack(spacing: 4) {
            Text(label).font(.caption).foregroundStyle(.secondary)
            Text(value).font(.body.monospacedDigit().weight(.medium))
        }
        .lineLimit(1).minimumScaleFactor(0.75)
        .frame(maxWidth: .infinity)
    }
}

private extension View {
    func inspectorGroup(_ inset: CGFloat, vertical: CGFloat) -> some View {
        self.frame(maxWidth: .infinity)
            .padding(.horizontal, inset)
            .padding(.vertical, vertical)
            .background(Color(white: 0.125), in: .rect(cornerRadius: 15))
            .overlay { RoundedRectangle(cornerRadius: 15).strokeBorder(.white.opacity(0.055)) }
    }
}

struct CursorLayer: View {
    let points: [CGPoint]
    let step: Step?

    var body: some View {
        GeometryReader { proxy in
            let view = step?.viewport ?? .canvas
            ForEach(points.indices, id: \.self) { i in
                Circle().fill(.mint).frame(width: 12, height: 12)
                    .opacity(Double(i+1) / Double(points.count))
                    .position(view.position(points[i], in: proxy.size))
            }
            if let point = step?.paths.first?.last {
                Circle().stroke(.mint, lineWidth: 2).frame(width: 24, height: 24)
                    .keyframeAnimator(initialValue: 0.0, trigger: step?.step) { ring, progress in
                        ring.scaleEffect(1 + 2 * progress).opacity(1 - progress)
                    } keyframes: { _ in
                        MoveKeyframe(0.0)
                        CubicKeyframe(1.0, duration: 0.55)
                    }
                    .position(view.position(CGPoint(x: point[0], y: point[1]), in: proxy.size))
            }
        }
    }
}

private struct LayaPanel: View {
    @ObservedObject var run: Run
    let side: CGFloat
    private let keys = ["up", "down", "left", "right"]

    var body: some View {
        let size = (side - 12) / 4
        HStack {
            Text(run.direction).font(.title3.bold()).foregroundStyle(.mint)
            Spacer()
            Text("Score +\(run.scoreGained)").monospacedDigit()
        }
        Grid(horizontalSpacing: 4, verticalSpacing: 4) {
            ForEach(0..<4, id: \.self) { row in
                GridRow {
                    ForEach(0..<4, id: \.self) { col in
                        tile(row, col, size: size)
                    }
                }
            }
        }
        LazyVGrid(columns: [.init(.flexible()), .init(.flexible())], spacing: 7) {
            ForEach(keys, id: \.self) { key in
                let value = run.latest?.probabilities?[key]
                VStack(spacing: 3) {
                    HStack {
                        Text(key.capitalized)
                        Spacer()
                        Text(value.map { String(format: "%.1f%%", $0 * 100) } ?? "—")
                            .monospacedDigit().foregroundStyle(.secondary)
                    }
                    .font(.caption)
                    ProgressView(value: value ?? 0).tint(.mint)
                }
            }
        }
    }

    private func tile(_ row: Int, _ col: Int, size: CGFloat) -> some View {
        let grid = run.displayedGrid ?? []
        let value = grid.count > row && grid[row].count > col ? grid[row][col] : 0
        return Text(value == 0 ? "" : String(value))
            .font(.system(size: size * 0.32, weight: .semibold, design: .rounded))
            .lineLimit(1).minimumScaleFactor(0.55)
            .frame(width: size, height: size)
            .foregroundStyle(.white)
            .background(value == 0 ? Color.white.opacity(0.06) : Color.teal.opacity(0.65),
                        in: .rect(cornerRadius: 7))
    }
}

private struct PlacementPanel: View {
    let step: Step?
    let side: CGFloat

    var body: some View {
        let size = (side - 21) / 8
        let move = step?.placement
        HStack {
            Text(move.map { "Piece \($0.slot + 1)" } ?? "Waiting for a move")
                .font(.title3.bold()).foregroundStyle(move == nil ? Color.secondary : .mint)
            Spacer()
            if let move {
                Text(move.lines == 1 ? "1 line" : "\(move.lines) lines")
                    .font(.callout).foregroundStyle(.secondary)
                    .help("Expected line clears")
            }
        }
        Grid(horizontalSpacing: 3, verticalSpacing: 3) {
            ForEach(0..<8, id: \.self) { row in
                GridRow {
                    ForEach(0..<8, id: \.self) { col in
                        let target = move?.cells.contains([row, col]) == true
                        let occupied = step?.grid?[row][col] == 1
                        RoundedRectangle(cornerRadius: size * 0.14)
                            .fill(target ? Color.mint : Color.white.opacity(occupied ? 0.66 : 0.08))
                            .frame(width: size, height: size)
                    }
                }
            }
        }
        if let move {
            Text("Row \(move.row + 1) · Column \(move.col + 1)")
                .monospacedDigit().foregroundStyle(.secondary)
        } else {
            Text("Open a Classic board and press Start.")
                .font(.callout).foregroundStyle(.secondary)
        }
    }
}

// Express the control rows and inspector in units of mirror width.
// AppKit can then constrain a single aspect ratio throughout a live resize.
private struct MirrorLayout: Equatable {
    let heightRatio: CGFloat
    let debug: Bool
    var columns: CGFloat { debug ? 2 : 1 }
    var totalHeight: CGFloat { heightRatio + 0.32 }

    func size(width: CGFloat) -> CGSize {
        CGSize(width: width * columns, height: width * totalHeight)
    }
}

private struct WindowSizing: NSViewRepresentable {
    let layout: MirrorLayout

    func makeNSView(context: Context) -> SizingView { SizingView() }

    func updateNSView(_ view: SizingView, context: Context) {
        view.layout = layout
    }

    final class SizingView: NSView {
        var layout: MirrorLayout? {
            didSet { if oldValue != layout { resizeWindow() } }
        }
        private var previous: MirrorLayout?

        override func viewDidMoveToWindow() {
            super.viewDidMoveToWindow()
            resizeWindow()
        }

        private func resizeWindow() {
            guard let window, let layout, let screen = window.screen ?? NSScreen.main else { return }
            let frame = window.frame
            let content = window.contentRect(forFrameRect: frame)
            let available = window.contentRect(forFrameRect: screen.visibleFrame)
            let limit = min(available.width / layout.columns, available.height / layout.totalHeight)
            let minimum = min(264, limit)
            let width = min(limit, max(minimum, content.width / (previous?.columns ?? 1)))
            previous = layout
            window.contentMinSize = layout.size(width: minimum)
            window.contentAspectRatio = layout.size(width: 100)
            var target = window.frameRect(forContentRect: CGRect(origin: .zero, size: layout.size(width: width)))
            let bounds = screen.visibleFrame
            target.origin.x = max(bounds.minX, min(frame.minX, bounds.maxX - target.width))
            target.origin.y = max(bounds.minY, min(frame.maxY, bounds.maxY) - target.height)
            window.setFrame(target, display: true)
        }
    }
}
