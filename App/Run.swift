import SwiftUI

/// Keep verification responsive through ordinary clears, then reduce polling.
enum PlacementVerification {
    static func cutoff(started: Double, lastFrame: Double, now: Double, mismatches: Int) -> Double? {
        guard now - started < 3, mismatches < 4 else { return nil }
        return max(lastFrame, now - 0.15)
    }
}

/// Active screen rectangle in the padded model canvas, supplied by the sidecar.
struct Viewport: Decodable, Sendable {
    let left, top, width, height: Int
    static let canvas = Viewport(left: 0, top: 0, width: 1280, height: 720)

    func position(_ point: CGPoint, in size: CGSize) -> CGPoint {
        CGPoint(x: (point.x - CGFloat(left)) * size.width / CGFloat(width - 1),
                y: (point.y - CGFloat(top)) * size.height / CGFloat(height - 1))
    }
}

struct Placement: Decodable {
    let slot, row, col, lines: Int
    let cells: [[Int]]
}

struct Step: Decodable {
    var placement: Placement? = nil
    let viewport: Viewport
    let point: [Int]
    let paths: [[[Int]]]
    let step, captureMS: Int
    let inferenceMS: Double
    var model: String? = nil
    var resume: Bool? = nil
    let ticket: String?
    let timestamp: String
    var grid: [[Int]]? = nil

    var blockBoard: [[Int]]? {
        guard let grid, grid.count == 8, grid.allSatisfy({ $0.count == 8 }) else { return nil }
        return grid
    }
    var probabilities: [String: Double]? = nil
    var readMS: Double? = nil
}

@MainActor
final class Run: ObservableObject {
    var blocks: Bool { mode == "blocks" }
    @Published var scoreGained = 0
    @Published var displayedGrid: [[Int]]?
    @Published var decisionCount = 0
    var direction: String {
        guard let path = latest?.paths.first, let a = path.first, let b = path.last else { return "—" }
        if abs(a[0] - b[0]) > abs(a[1] - b[1]) { return b[0] > a[0] ? "→ Right" : "← Left" }
        return b[1] > a[1] ? "↓ Down" : "↑ Up"
    }
    @Published private(set) var mode = "demo"
    private var streamSample: StreamSample?
    @Published var armed = false
    @Published var image: NSImage?
    @Published var streamFPS = 0.0
    @Published var arrivalGapMS: Double?
    @Published var deliveryMS: Double?
    @Published var streamStatus = "Connecting to MJPEG"
    @Published var latest: Step?
    @Published var status = "Ready"
    @Published var rate = 0.0
    @Published var trail: [CGPoint] = []
    @Published private var worker: Task<Void, Never>?
    private var generation = UUID()
    private var escape: Task<Void, Never>?
    private var monitors: [Any] = []
    var running: Bool { worker != nil }

    enum Policy: String, CaseIterable {
        case laya, s, m, l, ppo
        case pixelNetBlocks = "pixelnet-blocks"

        var title: String {
            switch self {
            case .laya: return "Laya-2048"
            case .ppo: return "PPO v3"
            case .pixelNetBlocks: return "PixelNet Blocks"
            case .s, .m, .l:
                let retrained = CommandLine.arguments.contains("--retrained-\(rawValue)")
                return "PixelNet \(rawValue.uppercased()) \(retrained ? "v2" : "v1")"
            }
        }
    }

    @Published var policy: Policy = .laya
    @Published var blockPolicy: Policy = .ppo
    var availablePolicies: [Policy] {
        installed.filter { blocks == [.ppo, .pixelNetBlocks].contains($0) }
    }
    private let installed = Policy.allCases.filter {
        $0 == .laya || $0 == .ppo || CommandLine.arguments.contains("--policy-\($0.rawValue)")
    }

    init() {
        let prefix = "--default-policy="
        if let argument = CommandLine.arguments.first(where: { $0.hasPrefix(prefix) }),
           let selected = Policy(rawValue: String(argument.dropFirst(prefix.count))),
           availablePolicies.contains(selected) {
            mode = "laya"
            policy = selected
        }
    }

    func selectGame(_ game: String) {
        guard game != mode else { return }
        // Retire the old session before SwiftUI renders a different board shape.
        stop("Ready")
        latest = nil
        displayedGrid = nil
        trail = []
        scoreGained = 0
        decisionCount = 0
        rate = 0
        clearStream()
        mode = game
    }

    func start() {
        guard !running else { return }
        let id = UUID()
        generation = id
        latest = nil
        decisionCount = 0
        scoreGained = 0
        displayedGrid = nil
        trail = []
        rate = 0
        status = "Connecting"
        worker = Task {
            defer { if generation == id { stop(status) } }
            do {
                if mode == "demo" {
                    try await simulate()
                    return
                }
                try await followStream()
            } catch {
                if generation == id { status = error.localizedDescription }
            }
        }
    }

    private func startSession() async throws -> LiveAPI.Start {
        while true {
            try Task.checkCancellation()
            do {
                return try await LiveAPI.start(armed: armed, mode: mode)
            } catch LiveAPI.BoardError.unreadable where blocks && armed {
                try Task.checkCancellation()
                status = "Paused · Bring Block Blast to the foreground"
                try await Task.sleep(for: .milliseconds(500))
            }
        }
    }

    private func followStream() async throws {
        let start = try await startSession()
        try Task.checkCancellation()
        let began = ProcessInfo.processInfo.systemUptime
        var after = began
        var prepared: Step?
        var rejectedFrames = 0
        while !Task.isCancelled {
            let step: Step
            if let next = prepared {
                prepared = nil
                step = next
            } else {
                let sample = try await nextSample(after: after)
                status = "Observing"
                do {
                    let selected = blocks ? blockPolicy.rawValue : policy.rawValue
                    step = try await LiveAPI.predict(start.run, sample, model: selected)
                } catch LiveAPI.BoardError.unreadable(let reason) {
                    try Task.checkCancellation()
                    status = "Paused · \(reason)"
                    rejectedFrames += 1
                    if !blocks || rejectedFrames > 3 {
                        try await Task.sleep(for: .milliseconds(500))
                    }
                    after = ProcessInfo.processInfo.systemUptime
                    continue
                }
            }
            try Task.checkCancellation()
            if step.resume != true {
                latest = step
                displayedGrid = step.grid
                if !blocks { decisionCount += 1 }
            }
            after = ProcessInfo.processInfo.systemUptime
            rate = Double(step.step) / max(0.001, after - began)
            if let ticket = step.ticket, armed {
                let fresh = try await nextSample(after: after)
                try Task.checkCancellation()
                do {
                    try await LiveAPI.commit(ticket, fresh.frame)
                    rejectedFrames = 0
                } catch LiveAPI.BoardError.unreadable {
                    // The server consumed the ticket before rejecting the frame.
                    try Task.checkCancellation()
                    status = blocks ? "Paused · Waiting for Block Blast" : "Paused · Rechecking before swipe"
                    rejectedFrames += 1
                    if !blocks || rejectedFrames > 3 {
                        try await Task.sleep(for: .milliseconds(500))
                    }
                    after = ProcessInfo.processInfo.systemUptime
                    continue
                }
                try Task.checkCancellation()
                if step.resume == true {
                    status = "Opening 2048…"
                    after = ProcessInfo.processInfo.systemUptime
                    continue
                }
                status = "Checking board…"
                guard let verification = try await verifySwipe(start.run) else {
                    status = "No visible board change · Stopped"
                    return
                }
                if blocks { prepared = verification.nextStep }
                if let score = verification.scoreGained {
                    scoreGained = score
                    displayedGrid = verification.grid
                }
                after = ProcessInfo.processInfo.systemUptime
                continue
            }
            status = "Gesture preview · No input sent"
            return
        }
    }

    private func verifySwipe(_ run: String) async throws -> LiveAPI.Verification? {
        // Check the first fresh frame after WDA returns, then allow animation retries.
        let started = ProcessInfo.processInfo.systemUptime
        var lastFrame = started
        var attempt = 0
        var readableMismatches = 0
        while !blocks || readableMismatches < 10 {
            try Task.checkCancellation()
            let now = ProcessInfo.processInfo.systemUptime
            let sample: StreamSample
            if blocks, let cutoff = PlacementVerification.cutoff(
                started: started, lastFrame: lastFrame, now: now, mismatches: readableMismatches
            ) {
                // A frame may have arrived while the previous check was in flight.
                // Consume only the latest fresh frame, never the same frame twice.
                sample = try await nextSample(after: cutoff)
            } else {
                if attempt >= (blocks ? 10 : 7) {
                    status = "Paused · Waiting for the verified board"
                    try await Task.sleep(for: .milliseconds(500))
                } else if attempt > 0 {
                    try await Task.sleep(for: .milliseconds(100))
                }
                sample = try await nextSample(after: ProcessInfo.processInfo.systemUptime)
            }
            lastFrame = sample.frame.received
            attempt += 1
            let result = try await LiveAPI.verify(run, sample.frame, lookahead: blocks,
                                                  model: blocks ? blockPolicy.rawValue : nil)
            try Task.checkCancellation()
            if result.changed { return result }
            if !blocks || result.unsettled != true { readableMismatches += 1 }
        }
        return nil
    }

    private func nextSample(after time: Double) async throws -> StreamSample {
        while ProcessInfo.processInfo.systemUptime - time < 2 {
            try Task.checkCancellation()
            if let sample = streamSample, sample.frame.received > time,
               ProcessInfo.processInfo.systemUptime - sample.frame.received < 0.2 {
                return sample
            }
            try await Task.sleep(for: .milliseconds(12))
        }
        throw URLError(.timedOut)
    }

    private func simulate() async throws {
        let start = Date()
        var index = 0
        while !Task.isCancelled {
            index += 1
            let angle = Double(index) * 0.32
            let point = [640 + Int(310 * cos(angle)), 360 + Int(150 * sin(angle))]
            let tap = index.isMultiple(of: 6)
            latest = Step(viewport: .canvas, point: point, paths: tap ? [[point]] : [], step: index,
                          captureMS: 0, inferenceMS: 0, ticket: nil, timestamp: Date().ISO8601Format())
            trail = Array((trail + [CGPoint(x: point[0], y: point[1])]).suffix(8))
            status = tap ? "Simulated tap" : "Simulated movement"
            rate = Double(index - 1) / max(0.001, Date().timeIntervalSince(start))
            try await Task.sleep(for: .milliseconds(350))
        }
    }

    func stop(_ message: String = "Stopped") {
        generation = UUID()
        worker?.cancel()
        worker = nil
        armed = false
        status = message
    }

    func mirror() async {
        clearStream()
        guard mode != "demo" else { return }
        while !Task.isCancelled {
            do {
                for try await sample in MJPEGStream.connect() {
                    try Task.checkCancellation()
                    let frame = sample.frame
                    let decoded = await Task.detached(priority: .userInitiated) { frame.decode() }.value
                    try Task.checkCancellation()
                    guard let decoded else { throw URLError(.cannotDecodeContentData) }
                    streamSample = sample
                    image = NSImage(cgImage: decoded, size: .zero)
                    streamFPS = sample.fps
                    arrivalGapMS = sample.intervalMS
                    deliveryMS = (ProcessInfo.processInfo.systemUptime - frame.received) * 1000
                }
            } catch {
                if Task.isCancelled { return }
                clearStream()
                streamStatus = "MJPEG unavailable · Check port 9100"
                if running { stop("Mirror disconnected") }
            }
            try? await Task.sleep(for: .seconds(1))
        }
    }

    private func clearStream() {
        streamSample = nil
        image = nil
        streamFPS = 0
        arrivalGapMS = nil
        deliveryMS = nil
        streamStatus = "Connecting to MJPEG"
    }

    func installStopKey() {
        guard monitors.isEmpty else { return }
        let mask: NSEvent.EventTypeMask = [.keyDown, .keyUp]
        if let local = NSEvent.addLocalMonitorForEvents(matching: mask, handler: { [weak self] event in
            self?.handle(event)
            return event
        }) { monitors.append(local) }
        if let global = NSEvent.addGlobalMonitorForEvents(matching: mask, handler: { [weak self] event in
            self?.handle(event)
        }) { monitors.append(global) }
    }

    private func handle(_ event: NSEvent) {
        guard event.keyCode == 53, !event.isARepeat else { return }
        escape?.cancel()
        if event.type == .keyDown {
            escape = Task {
                try? await Task.sleep(for: .seconds(1))
                if !Task.isCancelled { stop() }
            }
        }
    }
}
