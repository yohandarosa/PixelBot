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
                    diagnostics.frame(width: width)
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

    private var diagnostics: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 16) {
                if run.mode != "demo" {
                    Toggle("Preview only", isOn: $controls.previewOnly)
                        .toggleStyle(.switch).disabled(run.running)
                }
                if run.blocks || run.mode == "laya" {
                    Picker("Model", selection: run.blocks ? $run.blockPolicy : $run.policy) {
                        ForEach(run.availablePolicies, id: \.self) { policy in
                            Text(policy.title).tag(policy)
                        }
                    }
                    .pickerStyle(.menu)
                    .help("Switch at the next decision. The first use loads the model.")
                    if let key = run.latest?.model, let last = Run.Policy(rawValue: key) {
                        Text("Last decision · \(last.title)")
                            .font(.caption).foregroundStyle(.secondary)
                    }
                }
                Text(run.status).font(.headline).textSelection(.enabled)
                Divider()
                LazyVGrid(columns: Array(repeating: GridItem(.flexible(), alignment: .leading), count: 2), spacing: 14) {
                    metric("STEPS", String(run.latest?.step ?? 0))
                    metric("STEPS / S", String(format: "%.1f", run.rate))
                    metric("MJPEG FPS", String(format: "%.1f", run.streamFPS))
                    metric("FRAME GAP", milliseconds(run.arrivalGapMS))
                    metric("MAC DELAY", milliseconds(run.deliveryMS))
                    metric("INFERENCE", run.latest.map { String(format: "%.2f ms", $0.inferenceMS) } ?? "—")
                }
                if run.blocks {
                    PlacementPanel(step: run.latest)
                } else if run.mode == "laya" {
                    Text("Score gained  +\(run.scoreGained)").monospacedDigit()
                    LayaPanel(run: run)
                }
            }
            .padding(8)
        }
        .frame(maxWidth: .infinity)
        .background(Color(white: 0.105), in: .rect(cornerRadius: 18))
    }

    private func milliseconds(_ value: Double?) -> String {
        value.map { String(format: "%.1f ms", $0) } ?? "—"
    }

    private func metric(_ label: String, _ value: String) -> some View {
        VStack(alignment: .leading, spacing: 5) {
            Text(label).font(.caption).foregroundStyle(.secondary)
            Text(value).font(.title3.monospacedDigit().bold())
        }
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
    private let keys = ["up", "down", "left", "right"]

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            Text("BOARD READOUT").font(.caption.bold()).foregroundStyle(.secondary)
            Grid(horizontalSpacing: 4, verticalSpacing: 4) {
                ForEach(0..<4, id: \.self) { row in
                    GridRow {
                        ForEach(0..<4, id: \.self) { col in
                            tile(row, col)
                        }
                    }
                }
            }
            HStack {
                Text(run.direction).font(.title2.bold()).foregroundStyle(.mint)
                Spacer()
                Text("\(run.decisionCount)").monospacedDigit()
            }
            ForEach(keys, id: \.self) { key in
                let value = run.latest?.probabilities?[key] ?? 0
                HStack {
                    Text(key.capitalized).frame(width: 44, alignment: .leading)
                    ProgressView(value: value).tint(.mint)
                        .animation(.easeOut(duration: 0.15), value: value)
                    Text(String(format: "%.1f%%", value * 100))
                        .monospacedDigit().frame(width: 58, alignment: .trailing)
                }
            }
            Divider()
            Text(String(format: "Read %.1f ms   ·   %.1f FPS", run.latest?.readMS ?? 0, run.streamFPS))
                .font(.caption.monospacedDigit()).foregroundStyle(.secondary)
        }
        .padding(18)
        .frame(width: 244)
        .background(.white.opacity(0.05), in: .rect(cornerRadius: 18))
    }

    private func tile(_ row: Int, _ col: Int) -> some View {
        let grid = run.displayedGrid ?? []
        let value = grid.count > row && grid[row].count > col ? grid[row][col] : 0
        return Text(value == 0 ? "" : String(value))
            .font(.system(.body, design: .rounded).bold())
            .frame(width: 48, height: 48)
            .foregroundStyle(.white)
            .background(value == 0 ? Color.white.opacity(0.06) : Color.teal.opacity(0.65),
                        in: .rect(cornerRadius: 7))
    }
}

private struct PlacementPanel: View {
    let step: Step?

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            Text("MODEL PLACEMENT").font(.caption.bold()).foregroundStyle(.secondary)
            if let move = step?.placement, let board = step?.grid {
                Text("Piece \(move.slot + 1)").font(.title.bold()).foregroundStyle(.mint)
                Grid(horizontalSpacing: 3, verticalSpacing: 3) {
                    ForEach(0..<8, id: \.self) { row in
                        GridRow {
                            ForEach(0..<8, id: \.self) { col in
                                let target = move.cells.contains([row, col])
                                RoundedRectangle(cornerRadius: 3)
                                    .fill(target ? Color.mint : Color.white.opacity(board[row][col] == 1 ? 0.6 : 0.08))
                                    .frame(width: 23, height: 23)
                            }
                        }
                    }
                }
                Text("Row \(move.row + 1) · Column \(move.col + 1)")
                Text("Expected clears  +\(move.lines)").foregroundStyle(.secondary)
            } else {
                Text("Open a Classic board on the iPhone, then press Start to preview the next placement.")
                    .foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            }
        }
        .padding(18).frame(width: 244, alignment: .leading)
        .background(.white.opacity(0.05), in: .rect(cornerRadius: 18))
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
